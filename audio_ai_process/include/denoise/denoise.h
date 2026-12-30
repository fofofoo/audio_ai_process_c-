#pragma once

/**
 * @file denoise.h
 * @brief 流式语音降噪（NS）公共接口：16 kHz 单声道 float32 等长输出 + 固定延迟上报。
 *
 * 职责边界：
 *   - 只负责「16 kHz 单声道 float32 PCM → 降噪后等长 PCM」的流式处理，
 *     以及跨块状态维护与 reset()；
 *   - 不碰设备、不做重采样、不做 VAD / 声纹 / LogFBank；降噪输出由上层
 *     统一分送前端、VAD 与声纹（见 zl_audio_interaction_robot 设计稿的处理流水线）；
 *   - 当前只提供接口与直通占位实现：模型推理（GTCRN / DPDFNet / DFSMN 候选）
 *     尚未接入，delay_samples() 固定为 0，process() 原样拷贝输入。
 *
 * 接口契约（接口已冻结，后续模型实现不得改动签名与语义）：
 *   - 输入 / 输出均为 16 kHz 单声道 float32，逐块等长；允许原地处理（output == input）；
 *   - 固定延迟：输出样本 y[t] 对应输入样本 x[t - delay_samples()]，x[k < 0] 视作 0；
 *     调用方在时间轴 / 回填上按 delay_samples() 计入延迟；
 *   - reset() 清空全部跨块流式状态，等价于新建一条流；配置不变；
 *   - 非线程安全：所有接口应在同一线程调用，多路音频各自持有实例。
 *
 * 占位实现说明（M0）：
 *   - DenoiseConfig::model_path 为空时直接直通；
 *   - model_path 非空时因为模型后端尚未实现，构造时打印一条告警并回退直通占位，
 *     is_placeholder() 仍为 true；
 *   - 模型阶段落地后：model_path 指向 ONNX 文件，加载失败应在构造期抛异常，
 *     加载成功时 is_placeholder() 返回 false，delay_samples() 上报真实算法延迟。
 */

#include <cstddef>
#include <string>
#include <vector>

namespace audio_ai {

/// 降噪器构造配置；默认值即直通占位配置。
struct DenoiseConfig {
    std::string model_path;   ///< 降噪模型路径（模型阶段启用）；空 = 直通占位
    int sample_rate = 16000;  ///< 采样率（Hz）；固定 16 kHz，其他值构造抛 invalid_argument
};

/**
 * @brief 流式语音降噪器。
 *
 * 典型用法：
 *     audio_ai::Denoise denoise;                     // 默认直通占位
 *     std::vector<float> out;
 *     denoise.process(in, &out);                     // out 与 in 等长
 *     int delay = denoise.delay_samples();           // 占位实现为 0
 */
class Denoise {
public:
    /**
     * @brief 按配置构造降噪器。
     * @param config 采样率与模型路径
     * @throw std::invalid_argument sample_rate != 16000
     *
     * 当前阶段模型后端尚未实现：任何配置都会落到直通占位实现，
     * model_path 非空时额外向 stderr 打印一条告警，避免误以为降噪已生效。
     */
    explicit Denoise(DenoiseConfig config = {});

    // 未来持有 ONNX 会话与流式状态，禁止拷贝避免复制模型会话。
    Denoise(const Denoise&) = delete;
    Denoise& operator=(const Denoise&) = delete;

    /**
     * @brief 处理一块 16 kHz float32 PCM，输出等长结果。
     * @param input     输入样本指针；n_samples > 0 时不得为空
     * @param output    输出样本指针；n_samples > 0 时不得为空；允许 output == input
     * @param n_samples 本次块长（样本数，任意长度；0 视为空操作）
     * @return true 成功；false 参数非法（n_samples > 0 但指针为空）
     *
     * 输出与输入等长；输出相对输入的时间轴延迟见 delay_samples()。
     */
    bool process(const float* input, float* output, size_t n_samples);

    /**
     * @brief process 的 vector 便捷重载。
     * @param input  输入波形
     * @param output 输出波形；成功时 resize 为 input.size()
     * @return true 成功；false output 为空指针或底层处理失败
     */
    bool process(const std::vector<float>& input, std::vector<float>* output);

    /// 清空跨块流式状态，回到新建流；配置与延迟不变（占位实现无状态，空操作）。
    void reset();

    /// 固定算法延迟（样本数）：y[t] 对应 x[t - delay_samples()]；占位实现为 0。
    int delay_samples() const;

    /// 采样率（Hz），恒为 16000。
    int sample_rate() const { return config_.sample_rate; }

    /// 当前是否为占位 / 直通实现；后续接入模型且加载成功后返回 false。
    bool is_placeholder() const { return placeholder_; }

    const DenoiseConfig& config() const { return config_; }

private:
    DenoiseConfig config_;      ///< 构造配置（采样率 / 模型路径）
    bool placeholder_ = true;   ///< 当前阶段恒为 true，模型实现落地后按加载结果置位
};

}  // namespace audio_ai
