#pragma once

/**
 * @file tts.h
 * @brief TTS 公共接口：文本 -> 单声道 PCM / 16 位 WAV，输出采样率可配置。
 *
 * 职责边界：
 *   - 只负责「UTF-8 文本 -> 合成音频（float32 PCM 或 WAV 文件）」的推理封装与
 *     文件写出；不负责按句切分（SentenceSplitter）、音频下发与 SSE / 浏览器播放，
 *     那些属于 zl_audio_interaction_robot；
 *   - 不碰设备、不碰 ORT 头文件、不依赖 FreeType；WAV 写出只用标准库。
 *
 * 接口契约（接口已冻结）：
 *   - 输出 PCM：单声道 float32，范围 [-1, 1]，采样率见 TtsAudio::sample_rate；
 *   - 输出 WAV：RIFF / PCM、单声道、16 位有符号小端（浏览器 <audio> 可直接播放），
 *     采样率取 TtsAudio::sample_rate；
 *   - 空文本或纯空白文本（按 UTF-8 码点 + is_space 判定）返回 false，不产生音频；
 *   - 输出采样率由 TtsConfig::sample_rate 配置（默认 16000 Hz，允许 8000~192000 Hz）；
 *   - 非线程安全：模型阶段复用推理会话，所有接口应在同一线程调用。
 *
 * 占位实现说明（M0）：
 *   - TtsConfig::model_dir 为空时使用占位实现；非空时模型推理（sherpa-onnx 离线 TTS）
 *     尚未实现，构造时打印一条告警并回退占位，is_placeholder() 恒为 true；
 *   - 占位实现按文本长度合成一段 440 Hz 单声道正弦提示音（幅度 0.2，首尾各 5 ms
 *     线性淡入淡出防爆音），用于跑通「切句 -> 合成 -> 写 WAV -> 浏览器播放」链路：
 *     时长 = 非空白 Unicode 码点数 × 200 ms，夹在 [200, 10000] ms；按配置采样率生成；
 *   - 占位音频不是语音朗读，不代表真实 TTS 时长与音质；模型阶段落地后
 *     synthesize() 改为调用 sherpa-onnx，接口与失败语义保持不变。
 */

#include <cstddef>
#include <string>
#include <vector>

namespace audio_ai {

/// 合成结果：单声道 float32 PCM + 采样率。
struct TtsAudio {
    int sample_rate = 0;          ///< 采样率（Hz）；由 TtsConfig::sample_rate 决定
    std::vector<float> samples;   ///< 单声道 float32 PCM，范围 [-1, 1]

    /// 音频时长（毫秒，向下取整）；sample_rate <= 0 或空样本返回 0。
    int duration_ms() const {
        if (sample_rate <= 0 || samples.empty()) {
            return 0;
        }
        return static_cast<int>(samples.size() * 1000ULL /
                                static_cast<unsigned long long>(sample_rate));
    }
};

/// TTS 构造配置；默认值即占位配置。
struct TtsConfig {
    std::string model_dir;    ///< sherpa-onnx 离线 TTS 模型目录（模型阶段启用）；空 = 占位实现
    int sample_rate = 16000;  ///< 输出采样率（Hz）；默认 16000，允许 8000~192000
    int num_threads = 1;      ///< 推理线程数（预留给模型后端；占位实现忽略）
};

/**
 * @brief 文本转语音合成器。
 *
 * 典型用法：
 *     audio_ai::Tts tts;                                   // 默认 16 kHz 占位实现
 *     audio_ai::TtsAudio audio;
 *     tts.synthesize("你好", &audio);                      // PCM
 *     tts.synthesize_wav("你好", "results/tts_0.wav");     // 16 位 WAV 落盘
 */
class Tts {
public:
    /**
     * @brief 按配置构造合成器。
     * @param config 模型目录、输出采样率与线程数
     * @throw std::invalid_argument sample_rate 不在 [8000, 192000] 或 num_threads <= 0
     *
     * 当前阶段模型后端尚未实现：任何配置都会落到占位实现；model_dir 非空时
     * 向 stderr 打印一条告警，is_placeholder() 仍为 true。
     */
    explicit Tts(TtsConfig config = {});

    Tts(const Tts&) = delete;
    Tts& operator=(const Tts&) = delete;

    /**
     * @brief 把一段文本合成为 PCM。
     * @param text  待合成文本（UTF-8）；空串或纯空白返回 false
     * @param audio 输出参数：成功时写入 sample_rate 与单声道 float32 samples；
     *              函数一进入就清空，失败时保持为空
     * @return true 成功；false 空文本 / 纯空白 / audio 为空指针 / 合成失败
     */
    bool synthesize(const std::string& text, TtsAudio* audio);

    /**
     * @brief 把一段文本合成为 WAV 文件（单声道 16 位 PCM）。
     * @param text     待合成文本（UTF-8）
     * @param wav_path 输出 WAV 路径；父目录需已存在
     * @return true 成功；false 文本为空 / 合成失败 / 文件无法创建或写入失败
     *
     * 写入失败会删除半截文件，不留下看似完整的 WAV。
     */
    bool synthesize_wav(const std::string& text, const std::string& wav_path);

    /**
     * @brief 把已有 TtsAudio 写成单声道 16 位 PCM WAV 文件。
     * @param wav_path 输出 WAV 路径
     * @param audio    合成结果（采样率 > 0 且 samples 非空）
     * @return true 成功；false 参数非法 / 文件无法创建或写入失败
     *
     * WAV 头为 44 字节标准 RIFF（PCM format=1、单声道、16 位小端）；
     * float 样本先限幅到 [-1,1] 再按 ×32767 四舍五入量化为 int16。
     */
    static bool write_wav(const std::string& wav_path, const TtsAudio& audio);

    /// 输出采样率（Hz），来自构造配置。
    int sample_rate() const { return config_.sample_rate; }

    /// 当前是否为占位实现；后续接入 sherpa-onnx 模型且加载成功后返回 false。
    bool is_placeholder() const { return placeholder_; }

    const TtsConfig& config() const { return config_; }

private:
    TtsConfig config_;        ///< 构造配置（模型目录 / 采样率 / 线程数）
    bool placeholder_ = true; ///< 当前阶段恒为 true
};

}  // namespace audio_ai
