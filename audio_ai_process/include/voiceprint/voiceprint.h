#pragma once

/**
 * @file voiceprint.h
 * @brief 声纹公共接口：线性 PCM -> 预处理（去直流 + 有界归一化）-> 固定维 embedding。
 *
 * 职责边界：
 *   - 只负责「一段 16 kHz 单声道 float32 PCM → 固定维 embedding」的预处理与推理封装；
 *   - 不负责用户库（SQLite）、三处门控、speaker bank / stable reference 与阈值判定，
 *     那些属于 zl_audio_interaction_robot；
 *   - 不碰设备、不做 VAD、不碰 ORT 头文件。
 *
 * 输入口径（照 zl_audio_interaction_robot 设计稿「声纹与身份门控」）：
 *   - 必须是 NS 之后、增益之前的**线性** PCM（float32，约 [-1,1]）；不能用 ASR 的
 *     对数压缩增益音频，非线性压缩会扭曲动态、拉低余弦相似度；
 *   - 预处理固定在 extract() 内部完成，调用方不要重复做：
 *       1) 非有限值（NaN/Inf）直接失败；
 *       2) 限幅到 [-1,1]；
 *       3) 去直流：减去限幅后信号均值；
 *       4) 计算去直流后的 RMS，低于静音底限（1e-5）判为空 / 静音 / 纯直流输入，失败；
 *       5) 有界线性归一化：增益 = min(0.03 / rms, 6.0)，放大后峰值若超过 0.8
 *          再整体压到峰值 0.8；
 *   - 失败（空输入、静音、纯直流、非有限值、输出指针为空）返回 false，并清空输出；
 *   - 成功时输出长度恒为 embedding_dim()；余弦相似度由上层计算（不同模型空间阈值不可复用）。
 *
 * 占位实现说明（M0）：
 *   - VoiceprintConfig::model_path 为空时使用占位实现；非空时模型推理尚未实现，
 *     构造时打印一条告警并回退占位，is_placeholder() 恒为 true；
 *   - 占位实现仍完整执行上述预处理与失败判定，但输出 embedding 固定为 192 维单位
 *     常量向量（每维 1/sqrt(192)），任何有效输入之间余弦恒为 1.0，也不区分说话人，
 *     只用于把注册 / 门控 / 状态机链路跑通；
 *   - 模型阶段落地后按模型元数据更新 embedding_dim()，extract() 返回真实声纹向量，
 *     接口签名与失败语义保持不变。
 *
 * 线程模型：非线程安全（模型阶段复用推理会话），所有接口应在同一线程调用；
 * 多路并发请各自持有实例或外部加锁。
 */

#include <cstddef>
#include <string>
#include <vector>

namespace audio_ai {

/// 声纹提取器构造配置；默认值即占位配置。
struct VoiceprintConfig {
    std::string model_path;   ///< 声纹模型路径（模型阶段启用）；空 = 占位实现
    int sample_rate = 16000;  ///< 采样率（Hz）；固定 16 kHz，其他值构造抛 invalid_argument
};

/**
 * @brief 声纹 embedding 提取器（预处理 + 推理）。
 *
 * 典型用法：
 *     audio_ai::Voiceprint vp;                        // 默认占位实现
 *     std::vector<float> emb;
 *     if (vp.extract(pcm, &emb)) {                    // emb.size() == vp.embedding_dim()
 *         float cos = cosine(emb, reference);
 *     }
 */
class Voiceprint {
public:
    /// 占位实现的固定输出维度：与 x2 同款 ERes2NetV2 的 192 维对齐，便于上层先建库。
    static constexpr size_t kPlaceholderDim = 192;

    /**
     * @brief 按配置构造声纹提取器。
     * @param config 采样率与模型路径
     * @throw std::invalid_argument sample_rate != 16000
     *
     * 当前阶段模型后端尚未实现：任何配置都会落到占位实现；model_path 非空时
     * 向 stderr 打印一条告警，is_placeholder() 仍为 true。
     */
    explicit Voiceprint(VoiceprintConfig config = {});

    Voiceprint(const Voiceprint&) = delete;
    Voiceprint& operator=(const Voiceprint&) = delete;

    /**
     * @brief 从一段线性 PCM 提取固定维声纹 embedding。
     * @param samples   单声道 16 kHz float32 波形指针；n_samples > 0 时不得为空
     * @param n_samples 样本数
     * @param embedding 输出参数：成功时写入 embedding_dim() 个 float；
     *                  函数一进入就清空，失败时保持为空
     * @return true 成功；false 空输入 / 静音 / 纯直流 / 含 NaN 或 Inf / 输出指针为空
     *
     * 输入不会被修改；内部完成限幅、去直流与有界线性归一化。
     */
    bool extract(const float* samples, size_t n_samples,
                 std::vector<float>* embedding);

    /**
     * @brief extract 的 vector 便捷重载。
     * @param samples   单声道 16 kHz float32 波形
     * @param embedding 输出参数：成功时写入 embedding_dim() 个 float
     * @return 与指针版一致
     */
    bool extract(const std::vector<float>& samples,
                 std::vector<float>* embedding);

    /// 当前模型的 embedding 维度；占位实现为 kPlaceholderDim（192）。
    size_t embedding_dim() const { return embedding_dim_; }

    /// 采样率（Hz），恒为 16000。
    int sample_rate() const { return config_.sample_rate; }

    /// 当前是否为占位实现；后续接入模型且加载成功后返回 false。
    bool is_placeholder() const { return placeholder_; }

    const VoiceprintConfig& config() const { return config_; }

private:
    VoiceprintConfig config_;              ///< 构造配置（采样率 / 模型路径）
    size_t embedding_dim_ = kPlaceholderDim;  ///< 输出维度；模型阶段由模型元数据决定
    bool placeholder_ = true;              ///< 当前阶段恒为 true
};

}  // namespace audio_ai
