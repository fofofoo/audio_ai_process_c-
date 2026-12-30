/**
 * @file vad.cpp
 * @brief Vad 帧级状态机与占位后端实现：逐窗概率 -> 0/1/2/3 状态 + 两级静音判端。
 *
 * ============================================================
 * 这份代码是干什么的
 * ============================================================
 * Vad 把任意块长的 16 kHz 单声道 float32 PCM 切成固定 512 样本窗（32 ms），
 * 逐窗得到语音概率 p ∈ [0,1]，再按帧级 VAD 状态机输出 0/1/2/3 事件：
 *
 *     chunk -> window_buf_ -> 完整窗 -> p = 后端(窗) -> 状态机 -> VadEvent[]
 *
 * 职责边界：本文件只做帧级 VAD 推理封装与状态机，不做句级候选 / 端点检测、
 * 不做预缓冲、不碰设备与 ORT。zl_audio_interaction_robot 的 EndpointDetector
 * 消费 VadEvent 序列完成候选与句尾结算。
 *
 * M0 阶段没有 Silero ONNX 后端，placeholder_probability() 先给能量门限占位，
 * 只让状态机与链路跑通；模型阶段替换逐窗概率计算即可，状态机语义与公开接口不变。
 *
 * ============================================================
 * 设计取舍与关键约束
 * ============================================================
 *   1) 时长全部按样本计数（不读墙钟）：静音时长 = 当前窗尾 sample_pos_ - 首个
 *      静音窗起点 silence_start_，门槛换算为 deep/shallow_ms * sample_rate / 1000，
 *      离线回放 wav 与实时链路逐窗可复现；
 *   2) 静音起点取「首个低于 silence_threshold 的窗起点」而不是窗尾：这样
 *      800 ms 门槛恰好等于 25 个 32 ms 窗（含首个静音窗），与设计稿 ±1 窗口径一致；
 *   3) 一个块含多个完整窗时按窗顺序逐个产出事件，不合并、不丢事件；
 *   4) 末尾不足一窗的样本留在 window_buf_ 跨块保留；reset() 才丢弃；
 *   5) 占位后端只用窗内 RMS >= 0.003（约 -50 dBFS）映射为 p ∈ {0,1}，
 *      不加载模型、不代表真实 VAD 精度；model_path 非空时告警并回退占位，
 *      保证 M0 新工程带默认配置也能编译并跑通状态机；
 *   6) 非线程安全：window_buf_ / 状态机变量跨块存活，只允许单线程调用，
 *      多路音频各自持有实例。
 *
 * ============================================================
 * 调用顺序（对照各函数内编号）
 * ============================================================
 *   构造：
 *     1.1 校验采样率 / 窗长 / 阈值 / 判端时长
 *     1.2 预计算深、浅静音判端样本数
 *     1.3 预置占位标志；model_path 非空时告警回退占位
 *   流式处理：
 *     2.1 accept_waveform：样本追加到残留缓冲
 *     2.2 accept_waveform：循环切出完整窗，逐窗调用 step_window
 *     2.3 accept_waveform：丢弃已消费样本，保留不足一窗的尾巴
 *     3.1 step_window：求当前窗概率并推进样本位置
 *     3.2 step_window：非语音段判定 0 静音 / 1 语音开始
 *     3.3 step_window：语音段 p > silence_threshold 判 2 并清静音计时
 *     3.4 step_window：语音段静音候选累计 min_p / 起点，判 3 结束或继续 2
 *   占位后端：
 *     4.1 placeholder_probability：窗内 RMS 过固定门限给出 0/1 概率
 *   复位：
 *     5.1 reset：清空残留缓冲、语音段标志、静音计时与样本位置
 *
 * ============================================================
 * 用法
 * ============================================================
 *     audio_ai::Vad vad;
 *     std::vector<audio_ai::VadEvent> evs = vad.accept_waveform(chunk);
 *     for (const auto& ev : evs) {
 *         int state = static_cast<int>(ev.state);   // 0/1/2/3
 *     }
 *     vad.reset();                                  // 新一段流开始前重置
 */

#include "vad.h"

#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <utility>

namespace audio_ai {

namespace {

/// 占位后端的能量门限（RMS）：约 -50 dBFS。
/// 低于它输出 p = 0（会被 deep/silence 阈值当静音），高于它输出 p = 1（当语音）。
/// 门限只服务占位状态机联调，Silero 模型接入后整个占位后端会被替换掉。
constexpr double kPlaceholderRmsThreshold = 0.003;

/// 校验概率阈值是否落在 [0, 1]；用取反写法顺带拒绝 NaN。
bool is_probability(float value) {
    return value >= 0.0f && value <= 1.0f;
}

}  // namespace

// ============================================================
// 一、构造与配置
// ============================================================

// 校验 VadConfig 并预计算判端门槛；采样率固定 16 kHz，非法配置在构造期抛异常。
// 模型路径非空只打一条告警并回退占位，不阻断 M0 链路启动。
Vad::Vad(VadConfig config) : config_(std::move(config)) {
    // 1.1 配置校验：采样率与窗外参数不合法属于调用方配置错误，直接抛出
    if (config_.sample_rate != 16000) {
        throw std::invalid_argument(
            "Vad: 仅支持 16000 Hz 采样率，收到 " +
            std::to_string(config_.sample_rate) + " Hz");
    }
    if (config_.window_size <= 0) {
        throw std::invalid_argument("Vad: window_size 必须大于 0");
    }
    if (!is_probability(config_.speech_threshold) ||
        !is_probability(config_.silence_threshold) ||
        !is_probability(config_.deep_threshold)) {
        throw std::invalid_argument("Vad: 概率阈值必须落在 [0, 1] 区间");
    }
    if (config_.deep_silence_ms < 0 || config_.shallow_silence_ms < 0) {
        throw std::invalid_argument("Vad: 静音判端时长不能为负");
    }

    // 1.2 判端时长换算成样本数：全程按样本计数，离线回放与实时链路同一判据
    deep_silence_samples_ =
        static_cast<int64_t>(config_.deep_silence_ms) * config_.sample_rate / 1000;
    shallow_silence_samples_ =
        static_cast<int64_t>(config_.shallow_silence_ms) * config_.sample_rate / 1000;

    // 1.3 M0 阶段没有 Silero 后端：始终占位；显式配置模型路径时告警，避免误以为已启用
    placeholder_ = true;
    if (!config_.model_path.empty()) {
        std::fprintf(stderr,
                     "[Vad] 模型推理尚未实现，忽略 model_path=%s，回退能量门限占位\n",
                     config_.model_path.c_str());
    }
}

// ============================================================
// 二、流式处理
// ============================================================

// 接收任意块长 PCM，凑满 window_size 即逐窗推理；返回本次新产生的全部事件，
// 不足一窗的样本留在 window_buf_ 等下一块补齐，可能返回空 vector。
std::vector<VadEvent> Vad::accept_waveform(const std::vector<float>& samples) {
    std::vector<VadEvent> events;

    // 2.1 追加新样本到残留缓冲：空块也允许进入下面的统一流程
    window_buf_.insert(window_buf_.end(), samples.begin(), samples.end());

    // 2.2 只要有完整窗就按时间顺序逐窗推进状态机；不合并、不丢事件
    const size_t window = static_cast<size_t>(config_.window_size);
    size_t offset = 0;
    while (window_buf_.size() - offset >= window) {
        events.push_back(step_window(window_buf_.data() + offset));
        offset += window;
    }

    // 2.3 丢弃已消费前缀，只保留不足一窗的尾巴，避免缓冲随音频无限增长
    if (offset > 0) {
        window_buf_.erase(window_buf_.begin(),
                          window_buf_.begin() + static_cast<std::ptrdiff_t>(offset));
    }
    return events;
}

// 处理一个完整窗：计算概率 -> 推进 0/1/2/3 状态机 -> 生成带结束样本位置的事件。
// window 指向连续 window_size 个样本；内部状态全部在 Vad 成员里跨窗保留。
VadEvent Vad::step_window(const float* window) {
    // 3.1 推进样本位置到窗尾并求概率；后续时长判定统一用窗尾 sample_pos_
    const int64_t window_start = sample_pos_;
    sample_pos_ += static_cast<int64_t>(config_.window_size);
    const float p = placeholder_probability(window);

    VadEvent ev;
    ev.probability = p;
    ev.end_sample = sample_pos_;

    // 3.2 非语音段：低概率保持 0 静音；首次超过 speech_threshold 进入语音段并输出 1
    if (!in_speech_) {
        if (p <= config_.speech_threshold) {
            ev.state = VadState::kSilence;  // 0
        } else {
            in_speech_ = true;
            silence_start_ = -1;
            min_silence_p_ = 1.0f;
            ev.state = VadState::kSpeechStart;  // 1
        }
        return ev;
    }

    // 3.3 语音段内 p > silence_threshold：仍在说话（或浅停顿已恢复），
    //     清掉静音计时与最低概率，继续输出 2
    if (p > config_.silence_threshold) {
        silence_start_ = -1;
        min_silence_p_ = 1.0f;
        ev.state = VadState::kSpeechContinue;  // 2
        return ev;
    }

    // 3.4 语音段内出现静音候选：首个低概率窗记窗起点，后续维护最低概率；
    //     时长取窗尾 sample_pos_ - 静音起点，按深 / 浅两级门槛判 3 或继续 2
    if (silence_start_ < 0) {
        silence_start_ = window_start;
        min_silence_p_ = p;
    } else if (p < min_silence_p_) {
        min_silence_p_ = p;
    }
    const int64_t silence_samples = sample_pos_ - silence_start_;
    const bool deep_end = (min_silence_p_ <= config_.deep_threshold) &&
                          (silence_samples >= deep_silence_samples_);
    const bool shallow_end = (silence_samples >= shallow_silence_samples_);
    if (deep_end || shallow_end) {
        in_speech_ = false;
        silence_start_ = -1;
        min_silence_p_ = 1.0f;
        ev.state = VadState::kSpeechEnd;  // 3
    } else {
        ev.state = VadState::kSpeechContinue;  // 2
    }
    return ev;
}

// ============================================================
// 三、占位后端与复位
// ============================================================

// 占位概率：计算窗内 float32 RMS 与固定门限比较，返回 1.0（过门限）或 0.0（静音）。
// 仅用于 M0 联调状态机；Silero 模型接入后由 ORT 推理替换本函数内容。
float Vad::placeholder_probability(const float* window) const {
    // 4.1 用 double 累加避免长窗能量累计误差；门限之下的底噪一律当静音
    double sum_squares = 0.0;
    for (int i = 0; i < config_.window_size; ++i) {
        const double v = static_cast<double>(window[i]);
        sum_squares += v * v;
    }
    const double rms = std::sqrt(sum_squares / config_.window_size);
    return rms >= kPlaceholderRmsThreshold ? 1.0f : 0.0f;
}

// 复位到新建流状态：丢弃残留样本、退出语音段、清静音计时与样本位置。
// 保留构造配置（阈值、窗长）不变；模型阶段还需在此清空 encoder 状态张量。
void Vad::reset() {
    // 5.1 样本位置归零保证 end_sample 从本次流起点重新计数
    window_buf_.clear();
    sample_pos_ = 0;
    in_speech_ = false;
    silence_start_ = -1;
    min_silence_p_ = 1.0f;
}

}  // namespace audio_ai
