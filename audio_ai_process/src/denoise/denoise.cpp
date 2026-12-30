/**
 * @file denoise.cpp
 * @brief Denoise 直通占位实现：配置校验、等长处理与流状态复位。
 *
 * ============================================================
 * 这份代码是干什么的
 * ============================================================
 * Denoise 是 zl_audio_interaction_robot 音频前级统一使用的降噪接口：
 * 采集得到的 16 kHz 单声道 PCM 先经过它，再分送 LogFBank / VAD / 声纹。
 * M0 阶段模型（GTCRN / DPDFNet / DFSMN）尚未接入，本文件先给直通占位实现，
 * 把「等长输入输出、固定延迟上报、reset 清流状态」的契约冻结下来：
 *
 *     input[0..n) --process()--> output[0..n)（逐样本拷贝，delay_samples() == 0）
 *
 * 本文件不碰设备、不做重采样、不认识 ORT；模型阶段落地时只需要在
 * process() 内部换成真实推理并更新 delay_samples()，公开头文件保持不变。
 *
 * ============================================================
 * 设计取舍与关键约束
 * ============================================================
 *   1) 采样率固定 16 kHz：降噪模型与整条交互链路的口径都是 16 kHz，
 *      非 16 kHz 构造直接抛 std::invalid_argument，不偷偷重采样；
 *   2) 等长 + 固定延迟：y[t] 对应 x[t - delay_samples()]，占位无算法延迟，
 *      真实模型有预垫零时在 delay_samples() 上报，调用方据此计入时间轴；
 *   3) 允许原地处理（output == input）：占位实现天然满足，后续模型实现也要
 *      保证（或在内部自行拷贝），调用方不必为直通/模型切换准备两套缓冲；
 *   4) model_path 非空不抛异常：M0 新工程可能带着默认模型路径启动，这里
 *      打印一条告警并回退直通，保证会话状态机能先跑通；is_placeholder()
 *      始终报告真实状态，不会伪装成已启用降噪；
 *   5) 非线程安全：跨块状态（模型阶段的 STFT / 状态张量）只允许单线程访问，
 *      多路音频各自持有实例。
 *
 * ============================================================
 * 调用顺序（对照各函数内编号）
 * ============================================================
 *   构造：
 *     1.1 校验采样率固定 16 kHz
 *     1.2 预置占位标志；model_path 非空时告警并回退占位
 *   流式处理：
 *     2.1 process(指针版)：空块直接成功并校验非空指针
 *     2.2 process(指针版)：直通拷贝（原地处理跳过拷贝）
 *     2.3 process(vector版)：resize 输出后转发指针版
 *   状态与查询：
 *     3.1 reset()：占位无流式状态，保留复位边界
 *     3.2 delay_samples()：直通延迟恒为 0
 *
 * ============================================================
 * 用法
 * ============================================================
 *     audio_ai::Denoise denoise;                    // 默认直通占位
 *     std::vector<float> out;
 *     denoise.process(in, &out);                    // out.size() == in.size()
 *     int delay = denoise.delay_samples();          // 0
 */

#include "denoise.h"

#include <algorithm>
#include <cstdio>
#include <stdexcept>
#include <utility>

namespace audio_ai {

// ============================================================
// 一、构造与配置
// ============================================================

// 校验配置并初始化占位实现；采样率不是 16 kHz 直接抛异常，模型路径非空只告警。
// config 按值接收后保存，运行期其余接口只读；未实现模型后端的告警只打一次。
Denoise::Denoise(DenoiseConfig config) : config_(std::move(config)) {
    // 1.1 前端与模型口径固定 16 kHz，不允许静默接受其他采样率
    if (config_.sample_rate != 16000) {
        throw std::invalid_argument(
            "Denoise: 仅支持 16000 Hz 采样率，收到 " +
            std::to_string(config_.sample_rate) + " Hz");
    }

    // 1.2 M0 阶段没有模型后端：占位实现恒走直通；显式配置了模型路径时告警，
    //     避免调用方误以为真实降噪已经生效
    placeholder_ = true;
    if (!config_.model_path.empty()) {
        std::fprintf(stderr,
                     "[Denoise] 模型推理尚未实现，忽略 model_path=%s，回退直通占位\n",
                     config_.model_path.c_str());
    }
}

// ============================================================
// 二、流式处理
// ============================================================

// 指针版 process：处理 n_samples 个 float，输出等长；空块视为成功，
// 非空块要求 input / output 均非空。占位实现为逐样本直通拷贝。
bool Denoise::process(const float* input, float* output, size_t n_samples) {
    // 2.1 空块直接成功：上层刚建句时可能投递 0 样本块，不应当成错误
    if (n_samples == 0) {
        return true;
    }
    if (input == nullptr || output == nullptr) {
        return false;
    }

    // 2.2 直通占位：delay_samples() == 0，输出与输入逐样本相同；
    //     原地处理时跳过拷贝，避免自拷贝的未定义行为
    if (output != input) {
        std::copy_n(input, n_samples, output);
    }
    return true;
}

// vector 便捷重载：把输出调整为与输入等长后转发指针版。
// output 为空指针直接失败；空输入也走指针版的空块成功分支。
bool Denoise::process(const std::vector<float>& input,
                      std::vector<float>* output) {
    if (output == nullptr) {
        return false;
    }
    // 2.3 先 resize 输出，再统一走指针版，保持两份接口同一套校验逻辑
    output->resize(input.size());
    return process(input.data(), output->data(), input.size());
}

// ============================================================
// 三、状态与查询
// ============================================================

// 清空跨块流式状态；占位实现没有 STFT / 状态张量，保留空实现以
// 固定接口语义：下一块数据必须被当成新流的开头处理。
void Denoise::reset() {
    // 3.1 占位实现无跨块状态，无需清零；模型阶段在此清理流状态
}

// 返回固定算法延迟（样本数）：y[t] 对应 x[t - delay_samples()]。
// 直通实现不引入任何延迟，恒返回 0。
int Denoise::delay_samples() const {
    // 3.2 直通输出与输入同相，无预垫零
    return 0;
}

}  // namespace audio_ai
