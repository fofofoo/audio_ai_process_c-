/**
 * @file voiceprint.cpp
 * @brief Voiceprint 占位实现：线性 PCM 预处理（去直流 + 有界归一化）+ 固定维占位 embedding。
 *
 * ============================================================
 * 这份代码是干什么的
 * ============================================================
 * Voiceprint 把一段 16 kHz 单声道线性 PCM（NS 之后、增益之前）先做预处理，
 * 再提成固定维 embedding，供 zl_audio_interaction_robot 的用户库与三处门控
 * 做余弦比较：
 *
 *     PCM -> 限幅 [-1,1] -> 去直流 -> 有界 RMS 归一化 -> [声纹模型] -> embedding
 *
 * 职责边界：只做预处理与声纹推理封装；用户库、门控阈值、speaker bank、
 * stable reference 都在 zl_audio_interaction_robot，不在本文件。
 *
 * M0 阶段没有声纹 ONNX 模型：预处理与失败判定照设计稿完整实现，模型推理位置
 * 先输出 192 维单位常量向量（占位），只用于把注册 / 门控 / 状态机链路跑通。
 *
 * ============================================================
 * 设计取舍与关键约束
 * ============================================================
 *   1) 预处理固定在本类内部：x2 的 `_prepare_voiceprint_audio` 口径是
 *      「限幅 [-1,1] → 去直流 → 目标 RMS 0.03、增益上限 6、峰值上限 0.8」，
 *      调用方传原始线性 PCM 即可，不需要也不应该再重复处理；
 *   2) 空 / 静音 / 纯直流一律失败：去直流后 RMS < 1e-5 视为无有效语音，
 *      常量直流输入去均值后正好归零，因此会自然落到失败分支；
 *   3) 输入里出现 NaN / Inf 直接失败，避免污染整段统计与后续余弦计算；
 *   4) 占位 embedding 固定为 192 维单位常量向量：与 x2 同款 ERes2NetV2 维度对齐，
 *      上层可以先按 192 维建库；任何有效输入余弦恒为 1.0，不冒充说话人区分能力；
 *   5) 失败时输出 vector 保持为空，避免调用方误用半截 embedding；
 *   6) 模型路径非空只打一条告警并回退占位，不阻断 M0 链路启动；
 *   7) 非线程安全：模型阶段复用推理会话，所有接口应在同一线程调用。
 *
 * ============================================================
 * 调用顺序（对照各函数内编号）
 * ============================================================
 *   构造：
 *     1.1 校验采样率固定 16 kHz
 *     1.2 预置占位维度 192；model_path 非空时告警回退占位
 *   预处理（匿名 namespace 里的 prepare_audio）：
 *     2.1 空输入 / 空指针检查
 *     2.2 限幅 [-1,1] 并拒绝 NaN / Inf，拷贝进工作缓冲
 *     2.3 去直流：减去限幅后信号均值
 *     2.4 计算去直流后的 RMS，低于 1e-5 判空 / 静音 / 纯直流失败
 *     2.5 有界线性归一化：增益 = min(0.03 / rms, 6)，峰值超过 0.8 再整体压到 0.8
 *   提取：
 *     3.1 extract(指针版)：清空输出并校验参数 / 调用预处理
 *     3.2 extract(指针版)：占位阶段写入固定维单位常量向量
 *     3.3 extract(vector版)：转发指针版
 *
 * ============================================================
 * 用法
 * ============================================================
 *     audio_ai::Voiceprint vp;
 *     std::vector<float> emb;
 *     if (!vp.extract(pcm, &emb)) { 空 / 静音 / 直流，按提取失败处理 }
 *     // emb.size() == vp.embedding_dim() == 192（占位阶段）
 */

#include "voiceprint.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <utility>

namespace audio_ai {

namespace {

/// 有界线性归一化参数（照 x2 `_prepare_voiceprint_audio` 口径，设计稿已固化）。
constexpr double kTargetRms = 0.03;    ///< 目标 RMS
constexpr double kMaxGain = 6.0;       ///< 线性增益上限，防止把底噪放大成语音
constexpr double kPeakLimit = 0.8;     ///< 峰值上限，防止归一化后削波
constexpr double kSilenceRms = 1e-5;   ///< 去直流后 RMS 低于此值判为空 / 静音 / 纯直流

// 声纹预处理：限幅 -> 去直流 -> 有界线性归一化，结果写入 out。
// 返回 false 表示输入为空 / 非有限值 / 静音 / 纯直流，调用方必须按提取失败处理；
// 本函数不修改调用方输入，out 只在返回 true 时包含归一化后的波形。
bool prepare_audio(const float* samples, size_t n_samples,
                   std::vector<float>* out) {
    // 2.1 空输入与空指针直接判失败（声纹不能对空段建模）
    if (samples == nullptr || n_samples == 0) {
        return false;
    }

    // 2.2 限幅到 [-1,1] 并检查有限性；NaN 不满足 isfinite，直接拒绝
    out->resize(n_samples);
    double sum = 0.0;
    for (size_t i = 0; i < n_samples; ++i) {
        float x = samples[i];
        if (!std::isfinite(x)) {
            return false;
        }
        x = std::clamp(x, -1.0f, 1.0f);
        (*out)[i] = x;
        sum += static_cast<double>(x);
    }

    // 2.3 去直流：对限幅后的信号减均值，避免直流偏置主导 RMS 与声纹
    const double mean = sum / static_cast<double>(n_samples);
    double sum_squares = 0.0;
    for (size_t i = 0; i < n_samples; ++i) {
        const double v = static_cast<double>((*out)[i]) - mean;
        (*out)[i] = static_cast<float>(v);
        sum_squares += v * v;
    }

    // 2.4 去直流后的 RMS 是归一化与静音判据的唯一依据：
    //     纯直流信号在这里正好归零，因此与静音一起走失败分支
    const double rms = std::sqrt(sum_squares / static_cast<double>(n_samples));
    if (rms < kSilenceRms) {
        return false;
    }

    // 2.5 有界线性归一化：先按目标 RMS 放大（封顶 6 倍），再把峰值压到 0.8 以内
    const double gain = std::min(kTargetRms / rms, kMaxGain);
    double peak = 0.0;
    for (size_t i = 0; i < n_samples; ++i) {
        const double v = static_cast<double>((*out)[i]) * gain;
        (*out)[i] = static_cast<float>(v);
        peak = std::max(peak, std::abs(v));
    }
    if (peak > kPeakLimit) {
        const double scale = kPeakLimit / peak;
        for (float& v : *out) {
            v = static_cast<float>(static_cast<double>(v) * scale);
        }
    }
    return true;
}

}  // namespace

// ============================================================
// 一、构造与配置
// ============================================================

// 校验配置并初始化占位实现；采样率固定 16 kHz，模型路径非空只打一条告警。
Voiceprint::Voiceprint(VoiceprintConfig config) : config_(std::move(config)) {
    // 1.1 声纹模型固定 16 kHz 训练口径，其他采样率直接拒绝而不是偷偷重采样
    if (config_.sample_rate != 16000) {
        throw std::invalid_argument(
            "Voiceprint: 仅支持 16000 Hz 采样率，收到 " +
            std::to_string(config_.sample_rate) + " Hz");
    }

    // 1.2 占位阶段固定 192 维（对齐 ERes2NetV2）；显式配置模型路径时告警，避免误以为已启用
    embedding_dim_ = kPlaceholderDim;
    placeholder_ = true;
    if (!config_.model_path.empty()) {
        std::fprintf(stderr,
                     "[Voiceprint] 模型推理尚未实现，忽略 model_path=%s，回退占位实现\n",
                     config_.model_path.c_str());
    }
}

// ============================================================
// 二、提取
// ============================================================

// 指针版 extract：清空输出 -> 校验 -> 预处理 -> 占位 embedding。
// 任意失败返回 false 且 embedding 保持为空；成功输出 embedding_dim() 个 float。
bool Voiceprint::extract(const float* samples, size_t n_samples,
                         std::vector<float>* embedding) {
    // 3.1 输出指针与预处理是进入推理前的硬门槛；先清空输出避免残留上次结果
    if (embedding == nullptr) {
        return false;
    }
    embedding->clear();
    std::vector<float> prepared;
    if (!prepare_audio(samples, n_samples, &prepared)) {
        return false;
    }

    // 3.2 M0 占位阶段不消费 prepared 的波形特征，直接输出 192 维单位常量向量：
    //     每维 1/sqrt(192) 使 L2 范数为 1，上层任意两段有效音频余弦恒为 1.0；
    //     模型阶段在此改为把 prepared 喂给声纹 ONNX 并按模型元数据更新维度
    (void)prepared;
    const float inv_sqrt_dim =
        1.0f / std::sqrt(static_cast<float>(embedding_dim_));
    embedding->assign(embedding_dim_, inv_sqrt_dim);
    return true;
}

// vector 便捷重载：直接转发指针版，空 vector 在预处理阶段按空输入失败。
bool Voiceprint::extract(const std::vector<float>& samples,
                         std::vector<float>* embedding) {
    // 3.3 转发指针版，保证两份接口共享同一套失败语义
    return extract(samples.data(), samples.size(), embedding);
}

}  // namespace audio_ai
