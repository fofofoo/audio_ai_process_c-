/**
 * @file tts.cpp
 * @brief Tts 占位实现：文本 -> 正弦提示音 PCM / 16 位单声道 WAV（采样率可配置）。
 *
 * ============================================================
 * 这份代码是干什么的
 * ============================================================
 * Tts 把 zl_audio_interaction_robot 按句切出来的文本合成为音频，供 SSE
 * audio_ready 下发浏览器播放：
 *
 *     UTF-8 text -> synthesize() -> TtsAudio(float32 PCM) -> write_wav() -> WAV 文件
 *
 * 职责边界：只做文本到音频的合成与 WAV 写出；切句、播放调度、打断停播、
 * 文件命名与 HTTP 下发都在 zl_audio_interaction_robot，不在本文件。
 *
 * M0 阶段没有 sherpa-onnx 离线 TTS 模型：synthesize() 先按文本长度生成一段
 * 440 Hz 正弦提示音（PCM 或 WAV），让「切句 -> 合成 -> 落盘 -> 浏览器播放」
 * 链路可以先跑通；WAV 写出逻辑是真实实现，模型阶段可以直接复用。
 *
 * ============================================================
 * 设计取舍与关键约束
 * ============================================================
 *   1) PCM 用单声道 float32（范围 [-1,1]），与项目其余音频处理口径一致；
 *      WAV 写出时再量化为 16 位有符号小端 PCM，浏览器 <audio> 可直接播放；
 *   2) 文本有效性按 UTF-8 码点 + is_space 判断（复用 hk_mic_client 的
 *      text_utils），空串 / 纯空白返回 false，不生成空音频；
 *   3) 占位时长 = 非空白码点数 × 200 ms，夹在 [200, 10000] ms，防止长文本
 *      生成过大的提示音；这是占位估算，不代表真实 TTS 时长；
 *   4) 占位音为 440 Hz、幅度 0.2 的正弦波，首尾各 5 ms 线性淡入淡出，
 *      避免播放开始时爆音；
 *   5) 输出采样率由 TtsConfig::sample_rate 决定（8000~192000 Hz），占位音
 *      按该采样率直接生成，不做重采样；
 *   6) model_dir 非空只打一条告警并回退占位，保证 M0 新工程带默认配置可启动；
 *   7) WAV 写入失败会删除半截文件，避免上层把残缺文件当成可播放结果；
 *   8) 非线程安全：模型阶段复用推理会话，所有接口应在同一线程调用。
 *
 * ============================================================
 * 调用顺序（对照各函数内编号）
 * ============================================================
 *   构造：
 *     1.1 校验采样率范围与线程数
 *     1.2 预置占位标志；model_dir 非空时告警回退占位
 *   合成：
 *     2.1 synthesize：清空输出并校验输出指针
 *     2.2 synthesize：UTF-8 解码统计非空白码点数，空文本失败
 *     2.3 synthesize：估算占位时长并换算样本数，写入 sample_rate
 *     2.4 synthesize：生成 440 Hz 正弦 + 首尾 5 ms 淡入淡出样本
 *   WAV 写出：
 *     3.1 synthesize_wav：先合成 PCM，再调用 write_wav
 *     3.2 write_wav：校验参数与 RIFF 32 位长度上限
 *     3.3 write_wav：拼 44 字节标准 RIFF / WAVE 头（小端）
 *     3.4 write_wav：float 量化为 int16 小端分块写入，失败删除半截文件
 *
 * ============================================================
 * 用法
 * ============================================================
 *     audio_ai::Tts tts;                                   // 16 kHz 占位实现
 *     audio_ai::TtsAudio audio;
 *     tts.synthesize("你好", &audio);                      // float32 PCM
 *     tts.synthesize_wav("你好", "results/tts_0.wav");     // 16 位单声道 WAV
 */

#include "tts.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <stdexcept>
#include <utility>

#include "text_utils.h"

namespace audio_ai {

namespace {

constexpr double kPi = 3.14159265358979323846;
constexpr double kToneHz = 440.0;        ///< 占位提示音频率（Hz）
constexpr double kToneAmplitude = 0.2;   ///< 占位提示音幅度（满幅 1.0 的 20%）
constexpr int kFadeMs = 5;               ///< 首尾淡入淡出时长（毫秒），防爆音
constexpr int kMsPerChar = 200;          ///< 占位时长估算：每个非空白码点 200 ms
constexpr int kMinDurationMs = 200;      ///< 占位最短时长（毫秒）
constexpr int kMaxDurationMs = 10000;    ///< 占位最长时长（毫秒），防长文本生成过大提示音
constexpr int kMinSampleRate = 8000;     ///< 允许的最低输出采样率（Hz）
constexpr int kMaxSampleRate = 192000;   ///< 允许的最高输出采样率（Hz）

// 小端追加 16 位整数：WAV 头与 PCM 数据都按小端字节序写出（RIFF 规范）。
void put_u16(std::string* out, uint16_t value) {
    out->push_back(static_cast<char>(value & 0xFF));
    out->push_back(static_cast<char>((value >> 8) & 0xFF));
}

// 小端追加 32 位整数：用于 RIFF chunk size / sample rate 等头字段。
void put_u32(std::string* out, uint32_t value) {
    out->push_back(static_cast<char>(value & 0xFF));
    out->push_back(static_cast<char>((value >> 8) & 0xFF));
    out->push_back(static_cast<char>((value >> 16) & 0xFF));
    out->push_back(static_cast<char>((value >> 24) & 0xFF));
}

// 统计 UTF-8 文本里非空白 Unicode 码点数；空串 / 纯空白返回 0。
// 复用 text_utils 的 utf8_decode / is_space，保证与全仓库空白口径一致。
size_t count_non_space_chars(const std::string& text) {
    size_t count = 0;
    for (uint32_t cp : utf8_decode(text)) {
        if (!is_space(cp)) {
            ++count;
        }
    }
    return count;
}

}  // namespace

// ============================================================
// 一、构造与配置
// ============================================================

// 校验采样率与线程数并初始化占位实现；model_dir 非空只打一条告警。
Tts::Tts(TtsConfig config) : config_(std::move(config)) {
    // 1.1 采样率限制在 8k~192k 的合理范围，越界与非法线程数按配置错误抛出
    if (config_.sample_rate < kMinSampleRate ||
        config_.sample_rate > kMaxSampleRate) {
        throw std::invalid_argument(
            "Tts: sample_rate 必须在 8000~192000 Hz 之间，收到 " +
            std::to_string(config_.sample_rate) + " Hz");
    }
    if (config_.num_threads <= 0) {
        throw std::invalid_argument("Tts: num_threads 必须大于 0");
    }

    // 1.2 M0 阶段没有 sherpa-onnx 后端：始终占位；配置了模型目录时告警，避免误以为已启用
    placeholder_ = true;
    if (!config_.model_dir.empty()) {
        std::fprintf(stderr,
                     "[Tts] 模型推理尚未实现，忽略 model_dir=%s，回退正弦提示音占位\n",
                     config_.model_dir.c_str());
    }
}

// ============================================================
// 二、合成
// ============================================================

// 文本 -> 单声道 float32 PCM。占位实现按非空白码点数估算时长并生成 440 Hz 正弦音；
// 空文本 / 纯空白 / audio 为空指针 / 合成失败返回 false，且失败时音频保持为空。
bool Tts::synthesize(const std::string& text, TtsAudio* audio) {
    // 2.1 清空旧结果并校验输出指针：避免调用方拿到上一次合成残留的音频
    if (audio == nullptr) {
        return false;
    }
    audio->sample_rate = 0;
    audio->samples.clear();

    // 2.2 统计非空白 Unicode 码点；空串与纯空白无法合成，直接失败
    const size_t n_chars = count_non_space_chars(text);
    if (n_chars == 0) {
        return false;
    }

    // 2.3 估算占位时长并换算样本数：
    //     200 ms / 码点，夹在 [200, 10000] ms；采样率取自构造配置
    const size_t raw_ms = n_chars * static_cast<size_t>(kMsPerChar);
    const int duration_ms = static_cast<int>(std::clamp<size_t>(
        raw_ms, static_cast<size_t>(kMinDurationMs),
        static_cast<size_t>(kMaxDurationMs)));
    const size_t total_samples = static_cast<size_t>(
        static_cast<int64_t>(config_.sample_rate) * duration_ms / 1000);
    audio->sample_rate = config_.sample_rate;
    audio->samples.resize(total_samples);

    // 2.4 生成占位正弦：首尾各 5 ms 线性淡入淡出，淡入/淡出样本数不超过总长一半
    const double sr = static_cast<double>(config_.sample_rate);
    const double two_pi = 2.0 * kPi;
    const size_t fade_samples = std::min(
        total_samples / 2,
        static_cast<size_t>(config_.sample_rate) * kFadeMs / 1000);
    for (size_t i = 0; i < total_samples; ++i) {
        double v = kToneAmplitude *
                   std::sin(two_pi * kToneHz * static_cast<double>(i) / sr);
        if (fade_samples > 0) {
            if (i < fade_samples) {
                v *= static_cast<double>(i) /
                     static_cast<double>(fade_samples);
            } else if (i + fade_samples >= total_samples) {
                v *= static_cast<double>(total_samples - 1 - i) /
                     static_cast<double>(fade_samples);
            }
        }
        audio->samples[i] = static_cast<float>(v);
    }
    return true;
}

// 文本 -> WAV 文件：先合成 PCM，再按标准 RIFF/PCM16 写出；
// 任一环节失败返回 false，写入失败时 write_wav 负责删除半截文件。
bool Tts::synthesize_wav(const std::string& text,
                         const std::string& wav_path) {
    // 3.1 合成失败直接返回，不创建 / 不触碰目标文件
    TtsAudio audio;
    if (!synthesize(text, &audio)) {
        return false;
    }
    return write_wav(wav_path, audio);
}

// ============================================================
// 三、WAV 写出
// ============================================================

// 把 TtsAudio 写成单声道 16 位小端 PCM WAV（44 字节标准 RIFF 头）。
// 参数非法或写入失败返回 false；写失败会删除可能残留的半截文件。
bool Tts::write_wav(const std::string& wav_path, const TtsAudio& audio) {
    // 3.2 参数与长度校验：RIFF 的 chunk size 是 32 位，数据字节数上限约 4 GB，
    //     这里按 36 + data_bytes 不溢出 uint32_t 来限制样本数
    if (wav_path.empty() || audio.sample_rate <= 0 || audio.samples.empty()) {
        return false;
    }
    constexpr size_t kMaxDataBytes = 0xFFFFFFFFULL - 36ULL;
    if (audio.samples.size() > kMaxDataBytes / 2) {
        return false;
    }

    // 3.3 拼 44 字节 RIFF 头：PCM format=1、单声道、16 位、采样率取 audio.sample_rate；
    //     byte_rate = sample_rate * 2，block_align = 2（单声道 16 位）
    const uint32_t data_bytes =
        static_cast<uint32_t>(audio.samples.size() * 2);
    std::string header;
    header.reserve(44);
    header.append("RIFF", 4);
    put_u32(&header, 36u + data_bytes);
    header.append("WAVE", 4);
    header.append("fmt ", 4);
    put_u32(&header, 16u);                                  // fmt chunk 长度
    put_u16(&header, 1u);                                   // PCM 编码
    put_u16(&header, 1u);                                   // 单声道
    put_u32(&header, static_cast<uint32_t>(audio.sample_rate));
    put_u32(&header, static_cast<uint32_t>(audio.sample_rate) * 2u);  // byte rate
    put_u16(&header, 2u);                                   // block align
    put_u16(&header, 16u);                                  // 位深
    header.append("data", 4);
    put_u32(&header, data_bytes);

    // 3.4 分块量化并写成小端 int16：float [-1,1] 按 ×32767 四舍五入，
    //     非有限值防御性写 0；任何写入失败删除半截文件后返回 false
    std::ofstream out(wav_path, std::ios::binary | std::ios::trunc);
    if (!out) {
        return false;
    }
    out.write(header.data(), static_cast<std::streamsize>(header.size()));
    if (!out.good()) {
        out.close();
        std::remove(wav_path.c_str());
        return false;
    }

    constexpr size_t kChunkSamples = 4096;
    std::vector<unsigned char> bytes;
    bytes.reserve(kChunkSamples * 2);
    for (size_t offset = 0; offset < audio.samples.size();
         offset += kChunkSamples) {
        const size_t count =
            std::min(kChunkSamples, audio.samples.size() - offset);
        bytes.clear();
        for (size_t i = 0; i < count; ++i) {
            float v = audio.samples[offset + i];
            if (!std::isfinite(v)) {
                v = 0.0f;
            }
            v = std::clamp(v, -1.0f, 1.0f);
            int32_t sample = static_cast<int32_t>(
                std::lround(static_cast<double>(v) * 32767.0));
            sample = std::clamp<int32_t>(sample, -32768, 32767);
            const uint16_t u = static_cast<uint16_t>(sample);
            bytes.push_back(static_cast<unsigned char>(u & 0xFF));
            bytes.push_back(static_cast<unsigned char>((u >> 8) & 0xFF));
        }
        out.write(reinterpret_cast<const char*>(bytes.data()),
                  static_cast<std::streamsize>(bytes.size()));
        if (!out.good()) {
            out.close();
            std::remove(wav_path.c_str());
            return false;
        }
    }
    out.close();
    if (!out.good()) {
        std::remove(wav_path.c_str());
        return false;
    }
    return true;
}

}  // namespace audio_ai
