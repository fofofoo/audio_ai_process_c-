#pragma once

/**
 * @file vad.h
 * @brief 帧级 VAD 公共接口：逐窗输出语音概率与 0/1/2/3 状态（含深 / 浅两级静音判端）。
 *
 * 职责边界：
 *   - 只负责「16 kHz 单声道 float32 PCM → 逐 512 样本窗的语音概率 + 0/1/2/3 状态」，
 *     包含帧级 VAD 状态机（深静音 800 ms / 浅停顿 1200 ms 两级判端）与 reset()；
 *   - 不负责句级候选 / 端点检测（EndpointDetector）、预缓冲与会话状态机，
 *     那些属于 zl_audio_interaction_robot；
 *   - 不碰设备、不做重采样、不碰 ORT 头文件；输入必须是 NS 之后、增益之前的线性 PCM
 *     （与设计稿「VAD 看增益前」一致，避免对数压缩抬高底噪）。
 *
 * 帧级状态机口径（照 zl_audio_interaction_robot 设计稿，时长全部按样本计数）：
 *   - 0 静音：非语音段且 p <= speech_threshold；
 *   - 1 语音开始：非语音段且 p > speech_threshold，进入语音段并清静音计时；
 *   - 2 语音持续：语音段内 p > silence_threshold（清静音计时），或 p <= silence_threshold
 *     但静音尚未达到判端；静音期间维护最低概率 min_p 与静音起点；
 *   - 3 语音结束：静音期间 min_p <= deep_threshold 且静音时长 >= deep_silence_ms，
 *     或静音时长 >= shallow_silence_ms；退出语音段并清静音状态。
 *   静音时长从「首个低于 silence_threshold 的窗起点」算到当前窗终点；时长门槛换算成
 *   样本数（deep_silence_ms * sample_rate / 1000），与回调抖动无关。
 *
 * 接口契约（接口已冻结）：
 *   - accept_waveform() 接收任意块长，内部累计满 window_size（默认 512 样本 = 32 ms）
 *     即逐窗推理，按窗顺序返回 VadEvent（0/1/2/3 不合并、不丢事件）；
 *   - 末尾不足一窗的样本留在内部缓冲，等下一块补齐；reset() 会丢弃残留；
 *   - reset() 清零模型状态 / 样本缓冲 / 语音段与静音计时，等价于新建一条流；
 *   - 非线程安全：所有接口应在同一线程调用，多路音频各自持有实例。
 *
 * 占位实现说明（M0）：
 *   - VadConfig::model_path 为空时使用占位后端；非空时模型推理尚未实现，
 *     构造时打印一条告警并回退占位，is_placeholder() 恒为 true；
 *   - 占位后端不加载 Silero 模型，只用每窗 RMS 过固定能量门限得到 p ∈ {0.0, 1.0}
 *     （门限 0.003 ≈ -50 dBFS），仅用于把 0/1/2/3 状态机与新工程链路跑通，
 *     不代表真实 VAD 精度；模型阶段落地后替换逐窗概率计算，状态机与接口不变。
 */

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace audio_ai {

/// 帧级 VAD 状态，数值与设计稿的 0/1/2/3 一一对应。
enum class VadState : int {
    kSilence = 0,         ///< 0 静音：非语音段且 p <= speech_threshold
    kSpeechStart = 1,     ///< 1 语音开始：非语音段首次超过 speech_threshold
    kSpeechContinue = 2,  ///< 2 语音持续：语音段内，含未达判端的静音停顿
    kSpeechEnd = 3,       ///< 3 语音结束：达到深静音或浅停顿判端
};

/// 单个 512 样本窗的 VAD 输出。
struct VadEvent {
    float probability = 0.0f;              ///< 该窗语音概率，范围 [0, 1]
    VadState state = VadState::kSilence;   ///< 0/1/2/3 状态
    /**
     * 该窗在本次流内的结束样本位置（exclusive，从 reset() 起算，只计已判定窗）。
     * 本窗覆盖区间为 [end_sample - window_size, end_sample)；末尾尚未凑满一窗的
     * 残留样本不计入，直到凑满下一窗时随窗推进。调用方用它把事件映射回时间轴。
     */
    int64_t end_sample = 0;
};

/// VAD 构造配置；默认值来自 zl 设计稿的 vad.* 配置项（x2 口径）。
struct VadConfig {
    std::string model_path;        ///< Silero VAD ONNX 路径（模型阶段启用）；空 = 占位实现
    int sample_rate = 16000;       ///< 采样率（Hz）；固定 16 kHz，其他值构造抛 invalid_argument
    int window_size = 512;         ///< 推理窗长（样本）；Silero v5.1 固定 512（32 ms）
    float speech_threshold = 0.07f;   ///< 语音开始阈值：非语音段 p > 此值进入语音段
    float silence_threshold = 0.015f; ///< 静音阈值：语音段 p <= 此值视为静音候选
    float deep_threshold = 0.01f;     ///< 深静音阈值：静音段 min_p <= 此值走 800 ms 判端
    int deep_silence_ms = 800;        ///< 深静音判端时长（毫秒）
    int shallow_silence_ms = 1200;    ///< 浅停顿判端时长（毫秒）
};

/**
 * @brief 帧级流式 VAD。
 *
 * 典型用法：
 *     audio_ai::Vad vad;                                  // 默认配置 + 占位后端
 *     for (auto& ev : vad.accept_waveform(chunk)) {       // 一块可出多个事件
 *         int state = static_cast<int>(ev.state);         // 0 / 1 / 2 / 3
 *     }
 */
class Vad {
public:
    /**
     * @brief 构造 VAD 并校验配置。
     * @param config 窗长、阈值、判端时长与模型路径
     * @throw std::invalid_argument 采样率非 16000、窗长 <= 0、阈值不在 [0,1]、
     *        判端时长 < 0 时
     *
     * 当前阶段模型后端尚未实现：任何配置都会落到占位实现；model_path 非空时
     * 向 stderr 打印一条告警，is_placeholder() 仍为 true。
     */
    explicit Vad(VadConfig config = {});

    Vad(const Vad&) = delete;
    Vad& operator=(const Vad&) = delete;

    /**
     * @brief 喂一块 16 kHz 单声道 float32 PCM，返回本次凑满的全部窗事件。
     * @param samples 任意长度的音频块（可为空）
     * @return 按时间顺序排列的 VadEvent；不足一窗的样本留在内部缓冲，可能为空
     *
     * 一个块含多个完整窗时按窗顺序逐个输出 0/1/2/3，不合并、不丢事件。
     */
    std::vector<VadEvent> accept_waveform(const std::vector<float>& samples);

    /// 清零流状态：模型状态、残留样本缓冲、语音段标志、静音计时与样本位置。
    void reset();

    /// 当前是否处于语音段（最近一窗状态机判定结果）；初始与 reset 后为 false。
    bool in_speech() const { return in_speech_; }

    /// 推理窗长（样本数），来自构造配置。
    int window_size() const { return config_.window_size; }

    /// 采样率（Hz），恒为 16000。
    int sample_rate() const { return config_.sample_rate; }

    /// 当前是否为占位实现；后续接入 Silero 模型且加载成功后返回 false。
    bool is_placeholder() const { return placeholder_; }

    const VadConfig& config() const { return config_; }

private:
    /// 占位后端：窗内 RMS >= 固定能量门限返回 1.0，否则 0.0（模型阶段替换为 ONNX 概率）。
    float placeholder_probability(const float* window) const;

    /// 处理一个完整窗：先用当前后端求概率，再推进 0/1/2/3 状态机并返回事件。
    VadEvent step_window(const float* window);

private:
    VadConfig config_;                     ///< 构造配置（窗长 / 阈值 / 判端时长 / 模型路径）
    bool placeholder_ = true;              ///< 当前阶段恒为 true，模型实现落地后按加载结果置位

    int64_t deep_silence_samples_ = 0;     ///< 深静音判端门槛（样本数）
    int64_t shallow_silence_samples_ = 0;  ///< 浅停顿判端门槛（样本数）

    std::vector<float> window_buf_;        ///< 尚未凑满一窗的残留样本（跨块保留）
    int64_t sample_pos_ = 0;               ///< 本次流已判定窗累计消费的样本数
    bool in_speech_ = false;               ///< 是否处于语音段
    int64_t silence_start_ = -1;           ///< 当前静音段起始样本位置（窗起点）；-1 = 无静音
    float min_silence_p_ = 1.0f;           ///< 当前静音段内出现过的最低概率
};

}  // namespace audio_ai
