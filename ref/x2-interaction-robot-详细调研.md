# 灵犀交互（x2-interaction-robot）详细调研

> 参考项目：`ref/x2-interaction-robot-main`（AgiBot X2 语音交互模块，Python + ROS 2 Humble + AimDK 1.2）。
> 本文按「模块地图 → 外部接口 → 启动与线程 → 音频链路 → 唤醒 → 聆听/ASR → LLM → TTS/播放 → 状态机 → 打断 → 降级 → 记忆/动作/视觉 → 观测/测试」逐层拆解，最后列出关键参数与可借鉴点。
> 源码全部在 `ref/x2-interaction-robot-main/robot/` 下（路径均相对该目录）。

---

## 0. 一句话概览

机器人端一个 Python 进程 `InteractionAgent`（`agent/interaction_agent.py`，7837 行，rclpy 节点）负责**采集 → AEC/降噪 → 本地唤醒 → VAD 端点 → 会话状态机 → 调 PC 服务（分离/声纹/批量 ASR/TTS/知识库/视觉/LLM）→ 通过 ROS 2 话题播放 PCM → 记忆/动作/事件上报**。独立 PC 端提供推理服务（`interaction-pc` 不在本仓库，只能看到机器人端调用契约）。

关键特点：

- **ASR 是整句批量识别**：`POST /asr`（SenseVoice-Small）；仓库里流式 ASR 代码已禁用（`interaction_agent.py:1626`、`3271`、`3311` 注释）；句尾由**本地 Silero VAD** 判断。
- **is_final 不存在**：全仓 grep 无 `is_final`；没有 partial 文本送给 LLM，VAD 判句尾后整段音频送 ASR。
- **唤醒是本地 sherpa-onnx KWS**（chunk-16 zipformer），唤醒后做分离 + 复检 + 声纹锁定，再播「我在，你说」进入聆听。
- **LLM 走 OpenAI 兼容 `/v1/chat/completions`**（PC 代理或直连），流式 SSE；回复按 `。！？；` 切句，边生成边送 TTS。
- **TTS 走 PC 端 CosyVoice HTTP 流式 PCM**（`/tts/pcm_stream`），三级流水线（句子队列 → TTS → 音频队列 → 播放）播放到 `/aima/hal/audio/playback`。
- 默认是**多轮对话模式**（`MULTI_TURN_ENABLED=1`，60 s 聆听窗口），还保留一套「一句一唤醒」单轮模式（唤醒后 6 s 唤醒人窗口 + 6 s 旁人接管窗口）。

---

## 1. 目录与模块地图

```
robot/
  agent/                      编排器与运行期组件
    interaction_agent.py      主节点 InteractionAgent（7837 行）：
                              音频回调、VAD/唤醒状态机、录音、ASR/LLM/TTS 编排、
                              单轮逻辑、声纹客户端 VoiceprintRecognizer、Dashboard 事件
    multi_turn.py             MultiTurnMixin（811 行）：多轮候选音频队列、唤醒任务队列、
                              回复队列、错误上报、与 ConversationSession 的粘合
    conversation_session.py   ConversationSession（304 行）：纯规则状态机（无 ROS/网络/音频依赖）
    config.py                 统一服务地址（PC_HOST 派生 ASR/KB/VISION/TTS/声纹/分离/LLM URL）
    lvqe_aec.py               LocalVQE v1.4-AEC 流式封装（ctypes → liblocalvqe.so，16k，hop 16 ms）
    dfsmn_ns.py               DFSMN ANS 48k 流式降噪（ORT + soxr，16 帧 chunk = 320 ms，172 帧上下文）
    dfn3_denoiser.py          DeepFilterNet3 降噪（Rust LADSPA 插件，48k，30 ms 块）
    pcm_pacing.py             PcmPacer：按墙钟节拍发送 PCM（补偿帧处理耗时，不重放旧时间债）
    adaptive_audio.py         可选自适应 AGC/噪声门（存在但 interaction_agent.py 未导入，未接入主链路）
    speaker_bank_gate.py      库内他人声纹门控（0.50 / 裕度 0.10）
    stable_voiceprint.py      稳定声纹模板存取（多轮首句成功后保存）
    durable_memory.py         LongTermMemoryWorker：后台长期记忆提取（LLM JSON + 证据校验）
    multi_turn_diagnostics.py UtteranceDiagnostics：逐句证据目录（WAV + events.json）
    llm_request.py            llm_payload：按 INTERACTION_LLM_THINKING 追加 thinking 选项
  interaction/                通用交互组件
    silero_vad.py             Silero VAD ONNX 封装：0 静音 / 1 开始 / 2 持续 / 3 结束 + 两级判端
    conversation_memory.py    ConversationMemory：SQLite（users/conversations/memories），历史与长期记忆
    function_executor.py      FunctionExecutor：LLM tool call / 动作 → ROS 2 动作服务
    motions.py                预设动作表（挥手/握手/比心... motion id + area）
    memory_policy.py          姓名/忘记/优先级等保守的本地记忆规则
  wakeword/
    detector.py               WakeWordDetector：sherpa-onnx KeywordSpotter 流式唤醒 + 句尾补静音收尾
    models/                   唤醒模型（chunk-16 zipformer 3.3M）
  services/
    robot_camera_bridge.py    ROS 2 相机订阅 → Flask HTTP（/frame、/frame/base64、/health）
    camera_bridge_control.py / camera_security.py   相机桥启停校验与鉴权
  doa/                        DOA 实验模块；主链路只复用 AudioProcessor（解交织）与 MultiChannelAEC
  launch/run.sh               启动脚本（环境加载、单实例锁、相机桥、启动主进程）
  tests/                      离线单测与现场诊断脚本
config/                       配置模板与预设（runtime.env.example、presets/*.env）
scripts/                      部署、检查、模型下载、DFSMN 导出等脚本
container/                    Podman 镜像构建与运行
docs/cn|en/                   架构、接口、使用示例、FAQ、上手指南
```

---

## 2. 两端分工与外部接口

### 2.1 机器人端 ↔ PC 端（HTTP 服务，`agent/config.py`）

所有地址由 `PC_HOST`（`INTERACTION_PC_HOST` / `SERVICE_PC_IP`）派生，可用环境变量单独覆盖：

| 服务 | 默认端口 / 路径 | 机器人端调用点 | 请求 / 响应要点 |
|---|---|---|---|
| ASR | `8765` `POST /asr` | `process_audio` / `_multi_process_candidate` | 16 kHz 单声道 S16LE PCM（`application/octet-stream`），timeout 10 s；返回 `text`、`latency_ms`（SenseVoice-Small 批量） |
| 知识库 | `8088` `POST /search`、`POST /embed` | `get_context`、`_get_embedding` | `/search` 请求 `{query, top_k:3}`，timeout 5 s，返回 `results[].text`；`/embed` 供长期记忆向量 |
| 视觉 | `8091` `GET /describe` | `get_context` | timeout 2 s；返回 `description`；503 表示无新帧，失败直接跳过上下文 |
| LLM 代理 | `8092` `POST /v1/chat/completions` | `process_audio`、`_stream_llm_and_tts` | OpenAI 兼容；`stream:true` SSE；可直连外部兼容服务（`INTERACTION_LLM_URL`） |
| TTS | `8093` `POST /tts`、`/tts/stream`、`/tts/pcm_stream` | `_stream_llm_and_tts`、`_play_tts_cosyvoice` | CosyVoice2：`{text, speaker:"中文女", speed:0.9}`；`/tts` 返回 WAV base64；`/tts/stream` 逐行 NDJSON base64 WAV；`/tts/pcm_stream` 直接返回 PCM 流（默认优先级最高） |
| 说话人分离 | `8096` `POST /extract_target`（WeSep 为 `8097`） | `_extract_target_speaker_audio`、`_separate_wake_audio` | multipart：`mixed.wav` + `target_embedding`（JSON 向量）；返回 `audio_base64`、`best_similarity`、`sources_base64`、`selected_source`；WeSep 用 `enrollment_audio` |
| 声纹 | `8099` `POST /voiceprint/embed` | `VoiceprintRecognizer.extract_embedding` | 16 kHz S16LE PCM，返回 192 维 `embedding`（ERes2NetV2），建议 ≥0.5 s；本地同步用 pickle 持久化用户模板 |
| Dashboard | `18198` `POST /api/event` | `_emit_dashboard_event` | 异步事件旁路，timeout 0.2 s，仅用于可视化，失败不影响主链路 |
| 相机桥 | `8090`（机器人本机）`GET /frame`、`/frame/base64`、`/health` | PC 视觉服务读取 | Flask；最新帧缓存（`ROBOT_CAMERA_MAX_FPS=2`），帧龄 > `CAMERA_MAX_FRAME_AGE_SEC=3` 返回 503 |

鉴权：`security_http.py` 的 `requests` 包装只对**显式配置的内部服务 origin** 附加 `Authorization: Bearer <INTERACTION_SERVICE_TOKEN>`，相机桥用 `INTERACTION_CAMERA_TOKEN`，外部云端 LLM 不注入内部令牌。

### 2.2 ROS 2 接口（`interaction_agent.py` / `function_executor.py` / `robot_camera_bridge.py`）

| 方向 | 名称 | 类型 | 用途 |
|---|---|---|---|
| 订阅 | `/aima/hal/audio/capture` | `aimdk_msgs/msg/AudioCapture` | `raw_lvqe` / `raw_dfn3` 模式；QoS `BEST_EFFORT + VOLATILE + KEEP_LAST(50)`，含多路 mic + 回声参考通道 |
| 订阅 | `/agent/process_audio_output` | `aimdk_msgs/msg/ProcessedAudioOutput` | `proc` 模式（思必驰处理后音频 + 主控板 VAD 状态） |
| 发布 | `/aima/hal/audio/playback` | `aimdk_msgs/msg/AudioPlayback` | 播放 TTS/WAV PCM（50 ms 块，`S16LE`、`pcm`、`pkg_name="interaction_agent"`、`token_id`），发布深度 10 |
| 服务客户端 | `/aimdk_5Fmsgs/srv/RequestAudioFocus`、`AbandonAudioFocus` | aimdk_msgs/srv | 播放前申请音频焦点（priority 6）；`AbandonAudioFocus` 客户端已创建但代码未实际调用（打断/结束只停发 topic） |
| 服务客户端 | `/aimdk_5Fmsgs/srv/PlayTts`、`PlayAudioFile` | aimdk_msgs/srv | 内置 TTS（`TTS_BACKEND="playtts"` 回退路径）与音频文件播放 |
| 服务客户端 | `/aimdk_5Fmsgs/srv/SetMcPresetMotion`、`SetMcInputSource` | aimdk_msgs/srv | 动作执行（`function_executor.py`）；输入源切到 `node.interaction_agent`（priority 40） |
| 相机桥订阅 | `/aima/hal/sensor/rgb_head_front_center/rgb_image/compressed` | `sensor_msgs/msg/CompressedImage` | 相机桥缓存最新 JPEG（可被 `ROBOT_CAMERA_TOPIC` 覆盖） |

主链路**不发布 TF、不提供 HTTP 服务或 ROS Action**（文档 `docs/cn/interfaces.md`）。

### 2.3 HTTP 请求 / 响应 JSON 格式

约定：PC 各服务 `GET /health` 返回 200 即通（视觉 200 也可能带 `status=degraded`、`camera_ready=false`）；业务错误用 4xx/5xx + JSON `{"error": "..."}`，ASR 也可能 200 返回 `{"status": "error"|"failed", "error"/"message": "..."}`。鉴权头由 `security_http.py` 按目标 origin 自动附加（见 2.1）。

#### 2.3.1 ASR `POST :8765/asr`

- 请求体：16 kHz 单声道 S16LE 裸 PCM（`application/octet-stream`），无 JSON 包裹；超时 10 s。
- `/asr/stream` 地址在 `config.py` 有定义，但流式 ASR 已禁用，主链路不调用。

```json
// 200 响应
{ "text": "今天天气怎么样", "latency_ms": 87.5 }
```

#### 2.3.2 知识库 `:8088`

```json
// POST /search 请求（超时 5 s）
{ "query": "用户当前问题", "top_k": 3 }

// 200 响应
{ "results": [ { "text": "命中文本片段" } ] }

// POST /embed 请求（长期记忆向量，超时 5 s）
{ "texts": ["待向量化文本"] }

// 200 响应
{ "embeddings": [ [0.0123, -0.0456, "..."] ] }
```

#### 2.3.3 视觉 `GET :8091/describe`

无请求体，超时 2 s。200：`{"description": "画面描述文本"}`；503：`no_fresh_image`（无新帧，跳过视觉上下文）。

#### 2.3.4 LLM `POST :8092/v1/chat/completions`

请求头 `Authorization: Bearer <INTERACTION_LLM_KEY>`（外部云端 LLM 不附加内部令牌）。

```json
// 对话请求（stream=true 为流式回复，timeout 60 s；动作 tool 路由先发 stream=false，timeout 30 s）
{
  "model": "gpt-5.5",
  "messages": [
    { "role": "system", "content": "角色设定 + 当前用户 + 视觉/知识库/长期记忆" },
    { "role": "user", "content": "历史用户发言" },
    { "role": "assistant", "content": "历史模型回复" },
    { "role": "user", "content": "当前用户发言" }
  ],
  "temperature": 0.7,
  "top_p": 0.9,
  "max_tokens": 500,
  "stream": true,
  "tools": [],                       // 仅动作路由时携带，见下方工具定义
  "tool_choice": "required",         // "required" | "auto" | {"type":"function","function":{"name":"perform_motion"}}
  "thinking": { "type": "auto" }     // 可选，INTERACTION_LLM_THINKING=enabled/disabled/auto 时追加
}
```

`messages` 顺序：system（角色 + 动态上下文）→ 最近 5 轮 user/assistant 历史 → 当前 user。动作工具定义（`motions.get_tools_definition()`）：

```json
[
  { "type": "function", "function": {
      "name": "perform_motion",
      "description": "执行机器人预设动作……（描述里附全部可用动作名）",
      "parameters": { "type": "object", "properties": {
          "motion_name": { "type": "string", "description": "动作名称，可用动作：挥手, 握手, ..." },
          "interrupt":   { "type": "boolean", "description": "是否打断当前正在执行的动作", "default": true }
      }, "required": ["motion_name"] } } },
  { "type": "function", "function": {
      "name": "get_available_motions",
      "description": "获取机器人当前可执行的所有预设动作列表",
      "parameters": { "type": "object", "properties": {} } } }
]
```

非流式响应与 tool 往返：

```json
// 200 响应（stream=false）
{
  "choices": [{
    "message": {
      "role": "assistant",
      "content": "回复文本",
      "tool_calls": [ { "id": "call_x", "type": "function",
                        "function": { "name": "perform_motion", "arguments": "{\"motion_name\":\"挥手\"}" } } ]
    },
    "finish_reason": "stop"        // 有 tool_calls 时为 "tool_calls"
  }]
}

// 工具执行后追加回对话的两条消息
{ "role": "assistant", "content": null, "tool_calls": [ ... ] }
{ "role": "tool", "tool_call_id": "call_x",
  "content": "{\"success\": true, \"message\": \"动作 '挥手' 已成功执行\"}" }
```

流式响应（SSE）：

```text
data: {"choices":[{"delta":{"content":"你"},"finish_reason":null}]}
data: {"choices":[{"delta":{"content":"好"},"finish_reason":"stop"}]}
data: [DONE]
```

只取 `choices[0].delta.content` 与 `finish_reason`；`<think>...</think>` 段与 thinking 启发式文本不送 TTS。

长期记忆提取（同端点，timeout 30 s）：请求 `{"model", "messages":[{"role":"user","content":"<提取提示词 + 用户发言 JSON + 已有记忆 JSON>"}], "max_tokens":2400, "temperature":0.1}`，响应取 `choices[0].message.content`，其文本必须是以下 JSON：

```json
{
  "display_name": { "value": "小张", "source_id": 123, "evidence": "我是小张" },
  "facts": [ { "kind": "preference", "content": "用户喜欢简洁的回答。", "source_id": 123,
               "evidence": "我喜欢简洁的回答", "key": "preference:回答风格", "replaces": [] } ],
  "forget": [ { "scope": "selected", "memory_ids": [1], "source_id": 123, "evidence": "请忘记我喜欢咖啡这件事" } ]
}
```

`display_name` 可为 `null`；`kind ∈ name/preference/occupation/habit/interest/identity/explicit`；`scope ∈ selected/all/name`；每条 `evidence` 必须逐字出自 `source_id` 对应原句；`facts`/`forget` 各最多 12 项。

#### 2.3.5 TTS `:8093`

三个端点共用请求体：`{"text": "句文本", "speaker": "中文女", "speed": 0.9}`。

| 端点 | 响应格式 | 超时 |
|---|---|---|
| `POST /tts` | JSON `{"success": true, "audio_base64": "<base64 WAV>", "timing": {"inference_ms", "save_ms", "total_ms"}}` | 30 s |
| `POST /tts/stream` | NDJSON，每行 `{"chunk": "<base64 完整 WAV>"}`，最后 `{"done": true}` | 30 s |
| `POST /tts/pcm_stream` | 200 直接流式返回裸 PCM（单声道 S16LE），无 JSON 包裹；采样率见响应头 `X-Sample-Rate`（客户端固定按 `TTS_STREAM_SAMPLE_RATE=24000` 解释） | 连接 3 s、响应头 8 s |

`/tts` 与 `/tts/stream` 返回完整 WAV（采样率可能为 22050 等），客户端解码后重采样到 16 kHz（`/tts` 播放路径）或 24 kHz（流式播放路径）。降级关系：默认走 `/tts/pcm_stream`，失败则该段算 TTS 失败；关闭 `TTS_PCM_STREAM_ENABLED` 才走 `/tts/stream`，后者非 200/异常再降级 `/tts` 整段兜底。

#### 2.3.6 说话人分离 `POST :8096/extract_target`（`:8097` 为 WeSep）

请求为 `multipart/form-data`：

| 表单字段 | 类型 | 用途 |
|---|---|---|
| `audio` | 文件 `mixed.wav`（16 kHz 单声道 WAV） | 待分离的混合音频 |
| `target_embedding` | 文本：192 维浮点数组的 JSON 字符串 | MossFormer（8096）按声纹相似度选源 |
| `enrollment_audio` | 文件（16 kHz WAV） | WeSep（8097）用注册音频做 TSE；唤醒分离（8096）传唤醒句本身 |
| `debug_sources` | 文本 `"1"` | MossFormer 返回全部候选源 `sources_base64` |

MossFormer 响应（超时：交互 15 s / 唤醒 6 s）：

```json
{
  "status": "ok",
  "audio_base64": "<选中源音频，base64 WAV>",
  "selected_source": 1,
  "best_similarity": 0.71,
  "similarities": [0.12, 0.71],
  "sources_base64": ["<候选源 0 base64 WAV>", "<候选源 1 base64 WAV>"]
}
```

WeSep 响应：`{"audio_base64": "<base64 WAV>", "sample_rate": 16000}`（无 `status` 字段）。音频短于 0.8 s 不请求；旁人接管窗口用 `force_source` 直接选 `sources_base64[n]`。

#### 2.3.7 声纹 `POST :8099/voiceprint/embed`

- 请求体：16 kHz 单声道 S16LE 裸 PCM（`application/octet-stream`，去直流 + 受限线性归一化，建议 ≥0.5 s）；超时 5 s。`GET :8099/health` 做可用性检查（3 s）。
- 响应：

```json
{ "embedding": [0.001, -0.002, "..."], "duration_sec": 1.52, "latency_ms": 34.0 }
```

`embedding` 为 192 维（ERes2NetV2），空向量视为失败。

#### 2.3.8 Dashboard `POST /api/event`

默认地址由 `run.sh` 派生 `http://<PC>:18198/api/event`（代码兜底 `http://127.0.0.1:8098/api/event`，`INTERACTION_DASHBOARD_EVENT_URL` 可覆盖）。超时 0.2 s，异步旁路（队列上限 200、满丢最旧、失败静默）：

```json
{ "type": "asr", "ts": 1760000000000, "text": "你好", "user": "用户_1", "latency_ms": 120 }
```

| type | 关键字段 |
|---|---|
| `startup` | `services`: `{asr, voiceprint, separation, tts, vision}` |
| `conversation_state` | `phase`（idle/listening/thinking/speaking/acknowledging）、`user`、`binding`、`reply_id`、`timeout_s`、`deadline_ms`、`detail` |
| `wake` / `wake_voiceprint` | `keyword` / `status`（error/registered/matched/matched_relaxed/unmatched/registered_new/register_failed）、`user`、`detail` |
| `utterance` | 多轮候选与回复的逐阶段事件：`utterance_id`、`run_id`、`kind`、`binding`、`candidate_id`、`user`、`diagnostic_stage` / `reply_stage`、`reason`、`asr_ms`、`turn_id` 等 |
| `recording_start` / `recording_end` | 录音起止；`recording_end` 带 `duration_s`、`vad_events`、`candidate` |
| `asr` / `ctx` | `text`、`user`、`latency_ms` / `latency_ms`、`kb`、`vision` |
| `llm` / `bot_ready` | `text`、`latency_ms`（重试时带 `mode`、`request_id`） |
| `llm_retry` | `status`（started/failed）、`mode`、`request_id`、`parent_request_id`、`detail` |
| `tts` | `status`（done/failed）、`latency_ms`、`detail` |
| `interrupt` | `reason`（wake_word/speech/supplement）、`detail` |
| `speaker` | `status`（ignored/stable_saved/stable_save_failed 等）、`reason`、`user`、`binding`、`candidate`、`detail` |
| `listen` / `timeout` / `idle` | `timeout_s`、`takeover`、`user` / `reason`（audio_gap/listen_window_expired/recording_limit）、`duration_s`、`detail` / `clear_user`、`detail` |
| `action` | `action`、`function`、`source`（fast/tool_call/fallback/inline）、`status`（success/failed）、`detail` |
| `interaction_error` | `service`（asr/voiceprint/separation/llm/tts/playback/queue/wake/overlap/startup）、`message`、`detail`、`needs_wake`；清除时 `cleared: true` |
| `memory_status` | `user`、`memory_stage`、`turn_ids`、`memory_error` 等 |

#### 2.3.9 相机桥（机器人本机 `:8090`，Flask）

鉴权：请求带 `Authorization: Bearer <INTERACTION_CAMERA_TOKEN>`（令牌须 ≥32 字节），不通过返回 `401 {"error": "authentication required"}`；所有响应 `Cache-Control: no-store`。

| 端点 | 200 响应 |
|---|---|
| `GET /frame` | `image/jpeg` 二进制；响应头 `X-Frame-Timestamp`、`X-Frame-Count`、`X-Frame-Age-Seconds` |
| `GET /frame/base64` | JSON：元数据 + `{"image_base64": "...", "timestamp": 1760000000.0, "format": "jpeg"}` |
| `GET /health` | 元数据 JSON（`status == "ok"` 才 200） |

帧过期（> `CAMERA_MAX_FRAME_AGE_SEC=3 s`）、无帧或断流一律 `503`，body 为 `{...元数据, "error": "摄像头暂无新画面"}`。元数据字段：`status`（`ok` / `stale` / `no_data` / `stream_stopped`）、`pid`、`service_version`、`topic`、`frame_count`、`latest_frame_time`、`frame_age_seconds`、`max_frame_age_seconds`、`max_fps`、`stream_alive`。

### 2.4 ROS 2 消息与服务字段

`aimdk_msgs` 的 `.msg/.srv` 定义随 X2 固件/aimdk 安装，不在本仓库内；下表字段依据代码读写整理。

#### 2.4.1 订阅消息

`/aima/hal/audio/capture` — `aimdk_msgs/msg/AudioCapture`（`raw_lvqe` / `raw_dfn3` 模式；QoS `BEST_EFFORT + VOLATILE + KEEP_LAST(50)`）：

| 字段 | 含义 |
|---|---|
| `data.data` | `uint8[]`，交织 S16LE 原始 PCM（按帧排列）；前 `mic_channels` 路为麦克风，后 `ref_channels` 路为回声参考 |
| `mic_channels` | 麦克风通道数；默认链路期望 **4**，不匹配整帧丢弃 |
| `ref_channels` | 参考通道数；默认期望 **2** |
| `info.channels` | 总通道数（`mic_channels + ref_channels`） |

帧长 100 ms（16 kHz 下每通道 1600 样本，4+2 通道共 19200 字节）；mic0~3 为头顶 5 cm 正方形阵列，坐标 x=右、y=前、z=上。

`/agent/process_audio_output` — `aimdk_msgs/msg/ProcessedAudioOutput`（`proc` 模式；同一 QoS）：

| 字段 | 含义 |
|---|---|
| `audio_data` | `uint8[]`，16 kHz 单声道 S16LE PCM（思必驰已处理） |
| `audio_vad_state.value` | VAD 状态枚举：`0=NONE`、`1=BEGIN`、`2=PROCESSING`、`3=END` |

相机桥订阅 `/aima/hal/sensor/rgb_head_front_center/rgb_image/compressed` — `sensor_msgs/msg/CompressedImage`（深度 10）：只读 `data` 字段（JPEG 字节）。

#### 2.4.2 发布消息

`/aima/hal/audio/playback` — `aimdk_msgs/msg/AudioPlayback`（发布深度 10，每次约 50 ms 的 PCM）：

| 字段 | 固定值 / 含义 |
|---|---|
| `stamps` | `builtin_interfaces/Time`，发送时刻 |
| `info.channels` | `1` |
| `info.sample_rate` | `16000`（`/tts`、唤醒应答等路径）或 `24000`（流式 TTS 路径） |
| `info.sample_format` | `"S16LE"` |
| `info.coding_format` | `"pcm"` |
| `data.data` | `uint8[]`，PCM 字节 |
| `pkg_name` | `"interaction_agent"` |
| `token_id` | 本轮播放标识，如 `tts_<ms>`、`cosyvoice_<ms>`、`wake_<ms>`、`seg_<ms>` |

播放前先申请音频焦点；前后导静音与段间停顿同样以零 PCM 帧发布。

#### 2.4.3 服务（`/aimdk_5Fmsgs/srv/` 前缀，X2 为服务端）

`RequestAudioFocus` / `AbandonAudioFocus`（`aimdk_msgs/srv/...`）

```text
RequestAudioFocus.Request:  focus_requester.pkg_name = "interaction_agent"
                            focus_requester.priority = 6
调用 timeout 0.5 s；响应字段未被使用
AbandonAudioFocus：客户端已创建但未调用（打断/结束只停发 topic）
```

`PlayTts`（内置 TTS，回退路径 / 非多轮）

```text
Request:  header.header.stamp
          tts_req.text
          tts_req.priority_level.value = TtsPriorityLevel.INTERACTION_L6
          tts_req.priority_weight      = 0
          tts_req.domain               = "interaction_agent"
          tts_req.trace_id             = "trace_<ms>"
          tts_req.is_interrupted       = True
Response: tts_resp.is_success、tts_resp.error_message（测试工具另读 tts_resp.error_code）
调用 timeout 10 s
```

`PlayAudioFile`（播放主控板 `/var/tmp/` 下的 WAV 文件）

```text
Request:  request.header.stamp                     # 注意是 request.header，与 PlayTts 的 header.header 不同
          file.pkg_name           = "interaction_agent"
          file.file_name / file.file_path          # file_path 是父目录，如 "/var/tmp/"
          file.info.sample_rate   = 16000
          file.info.channels      = 1
          file.info.coding_format = "pcm"
          file.info.sample_format = "S16LE"
          file.priority           = 6（正式播放）/ 1（静音保活）
          file.priority_weight    = 50（正式播放）
Response: reponse.status.value（字段名拼写为 reponse；1=SUCCESS、5=INVALID、2=FAILURE）、
          reponse.message
调用 timeout 10 s；文件需先 SCP 到主控板 /var/tmp/
```

`SetMcPresetMotion`（预设动作）

```text
Request:  header.stamp
          input_source.name = "node.interaction_agent"、priority = 40、timeout = 1000
          motion.value = <动作 id，如挥手 1002>
          area.value   = <McControlArea：1 左手 / 2 右手 / 3 双手>
          interrupt    = true/false
Response: response.header.code（0=成功）、response.state.value（CommonState.RUNNING 也按成功处理）、
          response.task_id
```

`SetMcInputSource`（注册动作输入源；首次动作前依次 ADD、ENABLE）

```text
Request:  request.header.stamp
          action.value = McInputAction.INPUTACTION_ADD / INPUTACTION_ENABLE
          input_source.name = "node.interaction_agent"、priority = 40、timeout = 1000
Response: response.header.code == 0 视为成功
```

---

## 3. 启动流程

### 3.1 `launch/run.sh`

1. `flock` 单实例锁（`.run.lock`）→ `scripts/check_interaction_idle.py` 检查主链路空闲；
2. 可选启动相机桥：`robot/services/robot_camera_bridge.py` + `camera_bridge_control.py` 探测新帧（`ROBOT_CAMERA_AUTOSTART=1` 默认）；
3. `source scripts/load_robot_environment.sh`，加载顺序（后者覆盖前者）：
   `config/runtime.env` → `config/presets/audio-tuning-20260918.env` → `config/presets/multi-turn-20260920.env` → `robot/launch/private.env`；
4. 导出派生变量（服务地址、Dashboard URL、TTS PCM 开关与花括号超时、唤醒快速路径、VAD 阈值、能量门、多轮基线等）；
5. `python3 -u interaction_agent.py`（环境导出在进程内生效）。

### 3.2 `InteractionAgent.__init__`（`interaction_agent.py:1566`）与 `_finish_init`（`:1758`）

初始化顺序：

1. 状态变量（`is_processing/recording/listening/playing/wake_detected`、`_tts_session_id`、`_wake_generation`、滚动缓冲、预缓冲等）；
2. 原始音频处理链：`AudioProcessor(DOAConfig())` 解交织；`raw_lvqe` 创建 `LocalVQEAec` + `DFSMNStream(chunk=16 帧)`；`raw_dfn3` 创建 `MultiChannelAEC` + `DFN3StreamDenoiser`；
3. `MULTI_TURN_ENABLED` → `_init_multi_turn(globals())`（创建 `ConversationSession`、队列、锁、字典）；线程 `_listening_monitor` 启动；
4. `_finish_init`：
   - `ConversationMemory`（SQLite 对话历史与长期记忆）；
   - `VoiceprintRecognizer`（声纹服务 + pickle 声纹库）；
   - `FunctionExecutor`（动作，`ROBOT_MOTION_ENABLED` 默认 0）；
   - `_audio_queue = queue.Queue(maxsize=3)` + `_process_queue` 线程；
   - ROS 服务客户端（PlayTts / PlayAudioFile）；
   - 音频订阅（按 `INTERACTION_AUDIO_SOURCE` 选 capture 或 process_audio_output）；
   - `WakeWordDetector`（sherpa-onnx）+ 复检双实例预热线程 `_prewarm_wake_recheck`；
   - `SileroVAD`；
   - `_pre_generate_wake_audio` 后台预生成「我在，你说」并 SCP 到主控板 `/var/tmp/wake_response.wav`；
   - Dashboard 事件线程 `_dashboard_event_worker`；
5. 多轮模式再启动 `_multi_reply_worker`、`_multi_wake_worker`（`_start_multi_turn_workers`）；
6. `_start_memory_worker`（长期记忆后台线程）。

### 3.3 主循环

`main()`：`rclpy.init()` → `InteractionAgent()` → `rclpy.spin(node)`（音频回调、`play_wake_response` 里的服务等待等都在此上下文）→ Ctrl+C 退出时停 memory worker、销毁节点、`try_shutdown()`。

---

## 4. 线程模型总览

| 线程 | 启动点 | 职责 | 关键同步 |
|---|---|---|---|
| 主线程（rclpy spin） | `main` | 音频回调 `raw_audio_callback` / `audio_callback` → `_process_audio_data` → VAD/唤醒/录音；唤醒回调 `on_wake_word`；`_multi_resolve_wake` 中的 `rclpy.spin_until_future_complete` 也在此 | 音频回调里的 `_process_audio_data` 会拿 `_conversation.lock`、`_multi_capture_lock`；回调中的大部分动作是非阻塞/短锁 |
| `_process_queue` | `_finish_init` | 消费 `_audio_queue`（maxsize 3）：多轮 `CandidateAudio` → `_multi_process_candidate`；单轮元组 → `process_audio` | 候选处理调用分离/声纹/ASR HTTP 同步 |
| `_listening_monitor` | `__init__` | 每 0.5 s：单轮做录音 12 s 上限、回调断流、6+6 s 聆听超时；多轮调 `_multi_tick`（30 s 录音上限、断流、`session.expire`） | `_multi_capture_lock` + `session.lock` |
| `_multi_wake_worker` | `_start_multi_turn_workers` | 消费 `_multi_wake_jobs`（maxsize 2）→ `_multi_resolve_wake`（分离/复检/声纹/绑定/唤醒应答） | `session.lock`、`_multi_output_lock` |
| `_multi_reply_worker` | 同上 | 消费 `_multi_reply_queue`（maxsize 1）；每条新回复单独起线程 `_multi_run_reply`，避免旧 HTTP 请求占住调度线程 | `session.lock`；`_multi_progress_lock` |
| 每回复线程 `_multi_run_reply` | `_multi_reply_worker` | 调 `process_audio(b"", verified_reply=reply)` → LLM + TTS | 检查 `reply_current(reply)` |
| 每轮 TTS `_tts_worker` + `_cosyvoice_worker` | `_stream_llm_and_tts` | LLM 流 → 句子队列 → CosyVoice PCM 流 → 音频队列 → 播放发布 | `_tts_session_id`、`wake_detected`、`_conversation.lock`（`_multi_before_pcm`） |
| `_wake_lock_background` | 单轮 `on_wake_word` | 唤醒句分离→复检→声纹锁定，并触发「我在，你说」 | `_wake_state_lock`、`_wake_generation` |
| `play_wake_response` | `on_wake_word` / `_wake_lock_background` | 播唤醒应答并进入聆听 | `_wake_state_lock`、`_wake_response_session_id` |
| `_dashboard_event_worker` | `_finish_init` | 队列（maxsize 200）→ `POST /api/event` | 失败吞掉 |
| `_start_memory_worker` | `__init__` | `LongTermMemoryWorker` 循环提取长期记忆 | SQLite / LLM / embed HTTP |
| `_prewarm_wake_recheck` | `_finish_init` | 预热复检用的两个 sherpa 检测器 | 各自 `_audio_lock` |

会话规则与业务状态全部收敛在 `ConversationSession`（一把 `RLock`），其余线程只通过锁内检查「candidate/reply/wake 是否仍属于当前 binding/activity」决定是否继续。

---

## 5. 音频链路（采集 → 前处理 → VAD/唤醒输入）

### 5.1 三种音频源（`INTERACTION_AUDIO_SOURCE`）

| 模式 | 输入订阅 | 前处理 | 说明 |
|---|---|---|---|
| `raw_lvqe`（默认） | `/aima/hal/audio/capture` | 解交织 → 最强 mic 选路 + ref 均值 → LocalVQE v1.4 AEC（单通道，256 样本 hop = 16 ms，等长输出滞后 16 ms，单线程 RTF 0.32）→ DFSMN 降噪（48 kHz，fbank 40 ms 窗 / 20 ms 移，chunk 16 帧 = 320 ms，上下文 172 帧 = 3.44 s 全感受野，等长输出，链路固定延迟 ≈ 422 ms） | 2026-09-12 起默认；`LVQE_LIB_PATH/LVQE_MODEL_PATH/DFSMN_ONNX_PATH` 在 `audio_models/` |
| `raw_dfn3`（回滚） | 同上 | 解交织 → NLMS AEC（多通道）→ 最强 mic → DFN3（Rust LADSPA，48 kHz 30 ms 块，衰减上限 12 dB） | `INTERACTION_RAW_AUDIO_AEC` / `INTERACTION_RAW_AUDIO_DENOISE` 控制 |
| `proc`（回滚） | `/agent/process_audio_output` | 思必驰已做 AEC+波束+outgain4，直接 mono | 主控板给 `audio_vad_state` |

`raw_audio_callback`（`:2469`）的细节：

- `AudioProcessor.feed_and_extract(bytes(msg.data.data))` 解交织出 100 ms 帧（每帧 `mic_frame` 多通道 + `ref_frame` 参考通道）；
- `raw_lvqe`：按 AEC 前 mic 帧 RMS 选最强通道，`ref = mean(ref_frame)`，依次 `lvqe_aec.process(mono, ref)` → `dfsmn.process(mono)`；
- `raw_dfn3`：AEC 后按 RMS 选通道，DFN3 只处理选中通道；
- **参考通道回声门**（`RAW_AUDIO_REF_GATE_RMS=0.003`）：非播放时 `ref_rms` 超阈值 → 清空预缓冲并把当前帧置零（禁止扬声器回声成为下一轮）；播放期间不置零（留给打断判断）；
- 计算 `audio_end_at = received_at - 排队时长 - frontend_delay`（AEC hop 16 ms + DFSMN 输出延迟），用于多轮把候选起始时刻换算回声学时间轴；
- 播放期可选 `RAW_AUDIO_ECHO_DUMP` 落盘 pre/post/ref 2 s WAV 做回声对照诊断；
- 最终把 mono int16 16 kHz PCM 交给 `_process_audio_data(mono_pcm, vad_state_from_msg=0, audio_end_at=...)`。

### 5.2 增益与 VAD

- **增益** `apply_asr_gain`：对数压缩 `sign * log1p(|x|*AUDIO_GAIN/32768) * 32768 / log1p(AUDIO_GAIN)`（`AUDIO_GAIN` 默认 50，run.sh 40），避免线性放大削波；作用于 ASR 与唤醒；**VAD 永远看增益前音频**；声纹另走 `_prepare_voiceprint_audio`（去直流 + 受限线性归一化到 RMS 0.03、增益上限 6、峰值 0.8）。
- **VAD 来源**：
  - `raw_*` 链路：本地 `SileroVAD`（`interaction/silero_vad.py`）逐块处理增益前 `vad_audio_data`；
  - `proc` 链路：使用消息里的 `audio_vad_state`（SileroVAD 仍被喂以维持状态）。
- **SileroVAD 机制**（`robot/interaction/silero_vad.py`）：
  - 16 kHz，512 样本窗（32 ms），ONNX 输入 `input`（1×512）、`state`（2×1×128）、`sr`；状态机返回 0 静音 / 1 语音开始 / 2 语音持续 / 3 语音结束；
  - 默认阈值：`speech_threshold=0.07`、`silence_threshold=0.015`（run.sh 覆盖为 0.10 / 0.05，preset 为 0.05/0.05）；
  - **两级判端**：进入静音后累计 `_silence_min_probability`；若最低概率 ≤ `deep_silence_threshold=0.01` 且静音时长 ≥ `deep_silence_duration_ms=800` → 判结束；否则浅停顿需 ≥ `shallow_silence_duration_ms=1200`；`reset()` 清空 state/buffer/状态机；
  - 判端时长用 `time.time()` 墙钟计算（不是按样本数）。
- **冷却与预缓冲**：
  - TTS 结束后 `LISTEN_COOLDOWN_SEC=0.2` 内只喂 VAD + 填预缓冲，不触发录音；冷却后重置一次 VAD（清掉 TTS 回声造成的残留状态）；
  - 聆听/待机期滚动预缓冲 `PRE_RECORD_ROLL_SECONDS=0.3`，VAD 触发时拼回录音开头（补轻声起始的丢字）。

### 5.3 单轮模式 `_process_audio_data`（`:2601`）

1. `_raw_audio` 原样保存（声纹用）；维护唤醒滚动缓冲（1.5 s，播放中单轮也写）；
2. `audio_data = apply_asr_gain(raw)`；
3. 冷却/预缓冲逻辑；VAD 状态 `vad_state`；
4. 打断收音路径：`_barge_in_capture_active` 时只做能量端点收尾（见第 11 节），不混入普通录音门；
5. **唤醒检测**：`not self.listening or self.playing` 时把增益后音频转 float（× `WAKE_INPUT_GAIN`，默认 1.0）喂 `wake_detector.process_audio(..., end_of_utterance=(vad_state==3))`；VAD=3 且未命中且未聆听 → 保存漏唤醒音频（`recording/misses/`，2 s 防抖）；
6. 播放期 `_wake_word_pending` 分支做唤醒词打断的声纹复核 / 直接打断；
7. 聆听模式：`vad_state==1` 开始录音（拼预缓冲），`==2` 累积，`==3` 调 `_finish_recording()` 并返回；
8. `_finish_recording`（`:3140`）：本地有效性判定 → 拒绝或入 `_audio_queue`（maxsize 3）→ `_process_queue` 线程 → `process_audio`。

### 5.4 多轮模式 `_multi_process_audio_data`（`multi_turn.py:219`）

1. `audio = apply_asr_gain(raw)`；`vad = self.vad.process(raw)`（proc 模式用消息 VAD）；
2. 把 `raw` 追加到 `_wake_audio_rolling_buffer`（1.5 s 滚动）；
3. 拿 `_multi_capture_lock` + `session.lock`：
   - `vad == 1`：记录 `_multi_wake_observation = (onset, phase, binding, activity)`；
   - 若录音中但 `candidate_current` 失败（binding/activity 变了）→ 丢弃录音；
   - 若未录音且 `not _multi_wait_vad_start` 且 `vad in (1,2)`：调 `session.begin_candidate(onset)` 申请候选票据（校验 acoustic phase / deadline / binding）；成功则开始录音（挂上预缓冲），失败记原因并置 `_multi_wait_vad_start`；
   - 更新 `_multi_audio_watermark = audio_end_at`（超时到期时以声学时间截止）；
4. 喂唤醒检测：`wake_detector.process_audio(gain 后音频, end_of_utterance=(vad==3), context=observation, immediate_end=True)`（先占候选/唤醒归属，再入队，避免同一句既走 ASR 又走唤醒）；
5. 再次检查候选仍有效；录音累积（上限 `RECORD_SECONDS=30 s`），`vad==3` 或缓冲满或票据超 30 s → `_finish_recording()`（`multi_turn.py` 转 `_multi_finish_audio`）；
6. 不录音时维护预缓冲（`_pre_record_buffer` / `_pre_record_raw_buffer`，0.3 s）。

---

## 6. 唤醒链路

### 6.1 唤醒检测器 `WakeWordDetector`（`wakeword/detector.py`）

- sherpa-onnx `KeywordSpotter`：`encoder/decoder/joiner-epoch-12-avg-2-chunk-16-left-64.int8.onnx` + `tokens.txt` + `keywords_lingxi.txt`；`num_threads=1`、`feature_dim=80`、`max_active_paths=4`（可调）；`keywords_score` 默认 1.5、`keywords_threshold` 默认 0.20（run.sh 预设给到 score=300、阈值由 `INTERACTION_WAKE_KEYWORDS_THRESHOLD` 配，默认 0.0）；
- 流式喂入 `float32 [-1,1]` 音频；`_feed_and_decode_locked` 循环 `is_ready` → `decode_stream` → `get_result`，拿到关键词就 `reset_stream` 并回调；
- **句尾收尾**（sherpa 需要一小段后续音频才吐出句尾关键词）：
  - `end_of_utterance=True`（VAD 判结束）时：
    - 单轮：延迟 0.70 s（`INTERACTION_WAKE_END_FLUSH_DELAY_SEC`）后补 `3 × 0.2 s` 零音频收尾（容忍「灵犀 灵犀」双词中间停顿，停顿期间新语音到达会取消收尾）；
    - 多轮：`immediate_end=True` 立即补 3×0.2 s 零并收尾；
  - 备用空闲收尾：音频回调停止 0.45 s 后补静音收尾；
- 漏唤醒不消耗流：`reset()` 记录诊断日志（`[WAKE-DIAG]`）。

### 6.2 唤醒回调与门控

**单轮** `on_wake_word`（`interaction_agent.py:5496`）：

1. `_wake_audio_activity`：把 1.5 s 滚动缓冲分 20 ms 帧，要求 `max_rms ≥ WAKE_MIN_FRAME_RMS=0.003` 且 `active_frames ≥ WAKE_MIN_ACTIVE_FRAMES=2`，否则视为静音误唤醒并 reset；
2. 若正在播放：置 `_wake_word_pending=True`，等后续音频块在播放分支做复核：
   - 0~6 s 唤醒人轮次：对唤醒音频算 8099 声纹与 `wake_speaker_embedding` 余弦，≥ `ONE_WAKE_WAKE_GATE_THRESHOLD`（代码默认 0.2，run.sh 预设 0.5）才打断 TTS；
   - 旁人接管轮次：唤醒词直接打断不做声纹核对；
   - 低质量重唤醒提示期间：直接重开新轮次；
3. 非播放态：`_stop_tts_playback()`、`wake_detected=True`、停止当前录音/处理、递增 `_wake_generation`，启动 `_wake_lock_background` 后台线程；
4. `play_wake_response`（`:5908`）播「我在，你说」（优先预生成 WAV，降级实时 TTS），进入聆听并设超时（6+6 s，见第 12 节）。

**多轮** `_multi_on_wake_word`（`multi_turn.py:524`）：

1. 用 `session.lock` 检查观察值与当前 `binding/activity/phase` 一致（延迟到达的 KWS 结果不能跨状态）；
2. `session.begin_wake(onset)`：允许 `idle / listening / speaking`，`thinking` 拒绝；聆听超时已过则先 expire；
3. `reserve_wake_utterance(onset)`：同 onset 的候选票据移除，避免同一句再送 LLM；
4. 置 `_multi_wait_vad_start=True`，快照滚动缓冲，投 `_multi_wake_jobs`（满则结束尝试）→ `_multi_wake_worker` → `_multi_resolve_wake`。

### 6.3 唤醒审视链（分离 → 复检选路 → 声纹 → 身份）

单轮 `_wake_lock_background`（`:5576`）与多轮 `_multi_resolve_wake`（`multi_turn.py:564`）思路一致：

1. **分离提纯**：唤醒句送 `_separate_wake_audio`（8096 `/extract_target`，timeout 6 s，返回 2 路候选源）；失败回退原始音频（降级模式用帧法 SNR ≥ 13 dB 门控；单轮重唤醒提示）；
2. **唤醒词复检选路**：对分离出的每一路用独立 sherpa 检测器（a/b 两实例，避免破坏主检测器流状态）再跑一次 KWS：
   - 恰好 1 路命中 → 选该路；
   - 2 路都命中 → 多轮判 `overlap` 拒绝（「多人同时说话，暂时无法确认唤醒人」）；单轮 RMS 选路；
   - 0 路命中 → 拼音模糊选路：两路各送 ASR，转写归一化为无声调拼音串与唤醒词拼音做 `SequenceMatcher`（`min_score=0.5`、`min_margin=0.2`），选最高路；否则回退 RMS + 两路互相似度门控（≤ 0.30 才通过）；
   - 快速路径（`WAKE_FAST_PATH_ENABLED=1`）：两路复检并行，任一先命中立即触发「我在，你说」播放，另一路复核与声纹锁定继续；
3. **声纹**：选路音频经 `_prepare_voiceprint_audio` → 8099 `/voiceprint/embed` 得 embedding（失败/无效向量则拒绝）；单轮要求至少 1.5 s 音频；
4. **用户身份/绑定**：
   - 单轮 `_identify_wake_user_for_turn`：与声纹库所有用户参考模板取最大余弦 ≥ 0.30 匹配；≥0.20 宽松沿用；否则注册 `用户_N`；
   - 多轮 `_multi_match_wake_user`：与库中所有用户参考取最高分，≥ `min(ONE_WAKE_IDENTITY_THRESHOLD, ONE_WAKE_IDENTITY_FALLBACK_THRESHOLD)`=0.20 绑定已有用户，否则注册新用户；`session.bind()` → phase `acknowledging`；
   - 若 `attempt.phase == "speaking"`（播放中唤醒打断）：与 `attempt.reference` 比对 ≥ `ONE_WAKE_WAKE_GATE_THRESHOLD` 才 `accept_wake_interrupt()` → `_stop_tts_playback()` → 进入 `acknowledging`；
5. **唤醒应答**：优先预生成的 `/var/tmp/wake_response.wav`（`_pre_generate_wake_audio` 启动时合成并 SCP 到主控板，16 kHz 归一化），经 `_play_audio_file` 发送；失败降级 `play_tts("我在，你说")`；播完进入聆听（多轮 `session.listen(now)`，单轮 `listening=True` + 6+6 s 计时）。

---

## 7. 聆听、VAD 与批量 ASR

### 7.1 单轮模式（`MULTI_TURN_ENABLED=0`，`ONE_WAKE_ONE_TURN=1`）

- 聆听窗口：唤醒应答后 6 s 唤醒人窗口，超时后开放 6 s 旁人单句接管窗口（`ALLOW_BYSTANDER_AFTER_TIMEOUT=1`），共 12 s；
- 录音：VAD `state 1` 开始（拼预缓冲）、`state 2` 累积、`state 3` 调 `_finish_recording()`；`_listening_monitor` 每 0.5 s 检查：
  - 录音超过 12 s 硬上限 → 强制结束；
  - 音频回调断流超过 `AUDIO_CALLBACK_GAP_TIMEOUT_SEC`（默认 1.2 s，run.sh 2.0）→ 强制结束并 reset VAD；
  - 聆听超时 → 回 idle 并清理唤醒声纹锁定；
- `_finish_recording`（`:3140`）本地门控：
  - 录音时长 `< MIN_ASR_RECORDING_SECONDS=0.35` → 丢弃；
  - **联合能量/VAD 门**（防幻觉）：增益前 30 ms 峰值 RMS `_pre_peak_rms`、增益后 `_post_peak_rms`、录音期间 VAD 语音帧比例；
    - 增益前 `≥ 0.0065`（强信号线）：增益后 ≥0.02 且至少 1 帧 VAD 语音即通过；
    - 增益前 `0.0015~0.0065`：需要增益后 ≥0.02 且 VAD 帧/比例达标（普通 0.25 / 噪声区 ≤0.0051 时 0.50、至少 2 帧）；
  - 丢弃**不消耗聆听窗口**（窗口保持开启，继续听）；
  - 有效 → 打包 `(audio_data, raw_audio_data, trusted_barge_in, takeover_flag, wake_generation)` 入 `_audio_queue`（maxsize 3）；
- `process_audio`（`:4488`）：
  1. 过期 generation 丢弃；
  2. **分离门控**（`SPEAKER_SEPARATION_ENABLED=True`）：非受信打断 / 非旁人接管时，把原始音频送 8096 分离；服务端用 `wake_speaker_embedding` 对候选源算 `best_similarity`，`< ONE_WAKE_WAKE_GATE_THRESHOLD` 判非唤醒人 → 拒绝送 ASR（不写记忆）；分离不可用也拒绝（不送混合音频）；
     - 受信打断（`trusted_barge_in`）跳过二次门控；
     - 旁人接管窗口 `force_source=0`，跳过声纹核对；
  3. `POST ASR_URL`（8765 `/asr`，10 s 超时）→ `clean_asr_text`（去 `<|...|>` 标签、压空白）→ 校验含中文/英文/数字；
  4. 写 `ConversationMemory.add_message(..., "user", text)`；
  5. `get_context`（KB + 视觉并行）→ LLM（见第 8 节）；
  6. 失败/中文无效文本时重置 VAD 防状态死锁。

### 7.2 多轮模式（默认）

- **候选票据（`Candidate`）**：`_multi_process_audio_data` 在 VAD 语音开始时通过 `session.begin_candidate(onset)` 生成票据（校验 `candidate_rejection_reason`：必须在 listening/thinking/speaking，且 acoustic phase 在截止前）；录音期间票据绑定 `binding/activity`，状态变化即丢弃；
- `_finish_recording` → `_multi_finish_audio`（`multi_turn.py:320`）：把 `CandidateAudio(ticket, audio, raw, ended_at)` 放入 `_audio_queue`（maxsize 3）→ `_process_queue` → `_multi_process_candidate`（`multi_turn.py:347`）：
  1. 校验 `candidate_current(ticket)`（否则 `stale_candidate`）；
  2. **分离**：`_extract_target_speaker_audio(raw, target_embedding=session.reference)` → 选中单说话人音频 + 元数据；失败 `InteractionServiceError("separation")`；
  3. **声纹核验**：对选中音频提取 8099 embedding，与 `session.reference`（stable_reference 优先，否则 wake_reference）余弦；`< ONE_WAKE_WAKE_GATE_THRESHOLD` → 拒绝（`speaker_mismatch`，不送 ASR）；
  4. **speaker bank 门控**：`compare_speaker_bank(embedding, bound_user, bank, similarity, 0.50, 0.10)`：库内其他用户更匹配 → 拒绝（`speaker_bank_other_user`）；
  5. **整句 ASR**：`POST ASR_URL`（8765，10 s 超时）→ `text = clean_asr_text(result["text"])`；
  6. **会话接受** `session.accept(ticket, text, embedding, ended_at, now)`：
     - `meaningful_text`（过滤纯语气词：嗯啊哦... / um/uh...；数字算有效）；
     - 打断时 `interrupt_text_allowed`（≥3 个有效词/units）；
     - 若候选在 `thinking` 阶段到达且已有 reply → 合并为「原问题 + 用户补充或纠正（以最新要求为准）：新文本」；
     - 成功：设 `stable_reference`（首次）/生成 `Reply`（含 user/text/ended_at/interrupted），phase → `thinking`；
     - 拒绝原因：`empty_or_filler` / `interrupt_text_rule` / `stale_candidate`；
  7. 成功后：保存首个稳定声纹模板（`save_stable_reference`）、取消旧回复（`_stop_tts_playback` + 状态 interrupted/superseded）、写对话记忆、发 Dashboard `asr` 事件、回复放入 `_multi_reply_queue`（maxsize 1）。

- 多轮聆听计时：`_multi_tick`（`multi_turn.py`，由 `_listening_monitor` 每 0.5 s 调）：
  - 录音超过 `RECORD_SECONDS=30 s` 或回调断流超过 `AUDIO_CALLBACK_GAP_TIMEOUT_SEC` → `_finish_recording()`；
  - `session.expire(cutoff)`：聆听窗口到期且无候选/无唤醒 → phase idle 并清空绑定、声纹参考；`cutoff` 默认 `_multi_audio_watermark`（声学时间），但音频断流时用当前时间；
- 聆听窗口 `LISTENING_TIMEOUT_SEC=60` 秒（`WAIT_SECONDS=60.0`），每成功处理一句话后由 `reply_finished()` → `listen(now)` 重新计满；等待期间说话可持续多轮。

---

## 8. 上下文、LLM 与回复生成

### 8.1 上下文组装（`get_context`，`:5961`）

- `ThreadPoolExecutor(2)` 并行：
  - 知识库 `POST KB_URL /search` `{query, top_k:3}`，timeout 5 s，拼接 `results[].text`；
  - 视觉 `GET VISION_URL /describe`，timeout 2 s，返回 `description`（503 无新帧则跳过）；
- 两者任缺一端都返回空串，不阻塞主回复。

### 8.2 system prompt 与消息

`process_audio` 构建（`:4900-5250` 区段）：

- 角色设定「灵犀」（ENFJ、简洁 150 字内、语音 ASR 输入容错、纯中文无 emoji/列表/破折号、数字中文读法、不输出 think 标签等）；
- 明确的动作请求才插入 `build_motion_prompt()` 与 tools；否则不路由动作；
- 动态追加：当前用户称呼（`_get_user_display_name`，声纹账号 `用户_N` 仅内部标识）、视觉描述、知识库内容、长期记忆检索结果（`_retrieve_relevant_memories` 用 `/embed` 检索 top_k 3）；
- 历史：`ConversationMemory.get_history(AGENT_ID, turn_user)` 取最近 5 轮（user/assistant 成对）；
- 最后追加当前用户句子。

### 8.3 LLM 调用（`_stream_llm_and_tts`，`:6630`）

请求：

```json
{
  "model": "<LLM_MODEL>",
  "messages": [...],
  "temperature": 0.7,
  "top_p": 0.9,
  "max_tokens": 500,
  "stream": true
}
```

- `stream: true`（流式回复路径）；动作路由时先走一次**非流式**调用（`stream:false` + `tools`，`tool_choice` 为 `required`/`auto`，timeout 30 s；模型未调工具且为 required 时重试一次强制 `perform_motion`）；
- 请求头 `Authorization: Bearer LLM_KEY`；timeout 60 s；`llm_payload` 可加 `thinking` 选项（`INTERACTION_LLM_THINKING` = enabled/disabled/auto）；
- `fast_motion_request`：明确动作请求且本地 `infer_motion_name` 能解析 → 直接调动作服务、不走 LLM；
- 流式解析：`response.iter_content(chunk_size=1)` 逐字节累计行（记录首个正文字节时刻），识别 `data:` 行与 `[DONE]`，`json.loads` 取 `choices[0].delta.content`、`finish_reason`；记录 `sse_chunks / content_chunks / first_content_ms` 等诊断；
- 取消：每处检查 `_stream_cancelled()`（`wake_detected` / `_tts_session_id` 变化 / reply 不再 current）；关闭 `response` 并丢弃旧输出；
- **thinking 过滤**：`<think...>` 到 `</think>` 之间不送 TTS；`looks_like_reasoning_leak` + `THINKING_MARKERS`（"用户问的是"、"我需要"等）启发式；未闭合的 thinking 整段丢弃；
- **动作提取**：回复全文清洗后 `_extract_inline_motion(full_reply)` 提取 `perform_motion(...)` 并执行；`guard_unexecuted_motion_claim` 拦截「没有工具结果却声称已动作」的文本。

### 8.4 按句切分与 TTS 入队（`_feed_visible_text` / `_enqueue_tts_sentence`）

- `sentence_endings = '。！？；'`（只在句号/感叹号/问号/分号断，逗号不断）；
- 累计 `pending` 达到 `TTS_MIN_CHARS_FIRST=12`（首段）/ `TTS_MIN_CHARS_REST=45`（后续）才入队；流结束把剩余 `pending+buffer` 以 `final=True` 入队；
- `_enqueue_tts_sentence`：`sanitize_assistant_text`（清洗）、剔除 `perform_motion(...)`、`guard_unexecuted_motion_claim`、`split_tts_request_chunks(max_chars=80)` 再切块；
- 每块带 `pause_ms`：句末 `；` → `TTS_SHORT_PAUSE_MS=140`，其他 → `TTS_SENTENCE_PAUSE_MS=260`；
- 第一句入队时刻记为 `first_tts_enqueue_at`（首音频超时从此起算，不从 LLM 请求开始算）。

### 8.5 回复完成

- 等待 TTS 线程（`join(120)`，超时 `_stop_tts_playback`）；
- 写延迟指标 `latency_metrics_audio.jsonl`（首段入队、TTS 首字节、音频就绪、首段提交播放、`turn_complete_ms` 等）；
- 发 Dashboard `llm` / `bot_ready` / `bot_segment` 事件。

---

## 9. TTS 与播放流水线

### 9.1 配置

- `TTS_BACKEND = "cosyvoice"`（默认）；`PLAYTTS`（ROS 服务 `/aimdk_5Fmsgs/srv/PlayTts`）为旧回退；
- `COSYVOICE_URL` = `INTERACTION_COSYVOICE_URL` 或 `TTS_URL`（8093）；`TTS_PCM_STREAM_URL` 默认 `/tts/pcm_stream`（`TTS_PCM_STREAM_ENABLED=1`）；`COSYVOICE_STREAM_ENABLED=True`；
- 音色 `INTERACTION_COSYVOICE_SPEAKER=中文女`、语速 `0.90`；
- 输出采样率 `TTS_STREAM_SAMPLE_RATE=24000`；`TTS_STREAM_QUEUE_MAXSIZE=30`；
- 缓冲：首播前 `TTS_STREAM_START_BUFFER_SEC=0.20` s；之后 `TTS_STREAM_PUSH_BUFFER_SEC=0.25` s；`TTS_STREAM_PREFILL_ITEMS=1`、`PREFILL_TIMEOUT_SEC=0.20`；
- 超时：HTTP 首字节 `8 s`、首音频 `45 s`（自首句入队起算）、下段音频 `4 s`（watchdog）、audio focus `0.5 s`（等待 2 s）；
- 播放前导静音 `TTS_PLAYBACK_PREROLL_MS=120`；排空 `TTS_SPEAKER_DRAIN_SEC=0.15`；
- 首段清洗：`smooth_tts_segment_edges(lead_silence_ms=20)` 段首加 20 ms 静音 + 12 ms 边缘淡入淡出（流式路径 `fade_ms=0`）。

### 9.2 三级流水线（`_stream_llm_and_tts` 内）

```
LLM 流式线程 ──按句切分──▶ tts_queue ──▶ _cosyvoice_worker 线程 ──▶ audio_queue ──▶ 播放线程(发布 AudioPlayback)
   (SSE 解析)              (sentence,idx,pause)   (POST /tts/pcm_stream)     ((pcm,dur,pause),seg)
```

**① `_cosyvoice_worker`**（`_stream_llm_and_tts` 内嵌线程）：

- 逐句取 `tts_queue`；对每句 `requests.post(TTS_PCM_STREAM_URL, json={text,speaker,speed}, timeout=(3, 8), stream=True)`；
- `iter_content(4096)` 收 PCM：
  - 未开播且缓冲时长 ≥ 0.20 s，或已开播且缓冲 ≥ 0.25 s → `_flush_buffer(pause_ms)` 推入 `audio_queue`；
  - 首包 `smooth_tts_segment_edges`（20 ms lead silence）；
  - 句末 flush 剩余缓冲；
- 失败降级：`/tts/stream`（NDJSON 行 `{"chunk": base64(WAV)}` / `{"done": true}`，解码后按目标采样率重采样）→ 再降级 `_generate_cosyvoice_pcm_fallback`（非流式 `/tts`）；
- 音频队列满时 0.1 s 轮询等待；被取消时直接退出。

**② 播放循环**（同函数内）：

- `RequestAudioFocus`（`focus_requester.pkg_name="interaction_agent"`, priority 6）；
- 等待首个音频：deadline 从**首句进入 tts_queue 的时刻**起算，超时 45 s → `_abort_stalled_stream()`；
- 收到首个音频后：可等待 `PREFILL_ITEMS` 预填充（0.20 s 超时），发 `TTS_PLAYBACK_PREROLL_MS=120` 前导静音；
- 每段 PCM 按 `chunk_size = sample_rate * 2 * 0.05`（50 ms）切块：
  - `msg = AudioPlayback`：`stamps`、`info.channels=1`、`sample_rate`、`sample_format="S16LE"`、`coding_format="pcm"`、`data.data=list(chunk)`、`pkg_name`、`token_id`；
  - 多轮：`with session.lock: self._multi_before_pcm(my_session_id)` —— 在**首个真实语音 PCM** 前把会话从 `thinking` 切到 `speaking` 并校验 `_tts_session_id` 归属；通过后才发布；
  - `PcmPacer.begin_frame/finish_frame` 按墙钟节拍发送（不重放落后时间债，记录 `rebases/late_frames/max_gap`）；
- 段间静音：按 `pause_after_ms` 发送零 PCM（同样走 pacer，且多轮用 `_multi_publish_silence` 校验 session 归属）；
- 排空：每段发完更新 `last_pcm_sent_at`；无新音频超过 `TTS_SPEAKER_DRAIN_SEC=0.15` → 视为扬声器播完，`playing=False` 立即开放唤醒（上游流可继续在后台收尾，`_tts_stream_open` 仍为 True）；
- watchdog：排空后上游断流超过 `TTS_STREAM_NEXT_AUDIO_TIMEOUT_SEC=4 s` → `_abort_stalled_stream()`（关闭响应、往 tts_queue 放 None、记录 TTS failure）；
- 结束：`playing`/`_tts_stream_open` 复位（仅当 `_tts_session_id` 未变），join CosyVoice 线程（取消时只等 0.2 s）。

**③ 单轮 `play_tts`**（`:6043`）：

- `_play_tts_cosyvoice`（`:6090`）：非流式 `POST /tts` 整段 WAV base64 → 重采样 16 kHz → 存 `/var/tmp/cosyvoice_*.wav` → 多轮走 `_play_audio_file(..., pcm_data=frames)`，单轮 SCP 到主控板后经音频流 topic 播放（PlayAudioFile 服务为降级）；
- `_play_tts_playtts`：ROS 服务 `PlayTts`（内置 TTS）；
- `_play_audio_file`（`:6491`）：读文件/内存 PCM → 120 ms 前导静音 → 按 50 ms 发布 `AudioPlayback`，带 `session_id`/`wake_detected` 打断检查与 `PcmPacer`；多轮首个真实 PCM 前过 `_multi_before_pcm`。

**④ 唤醒应答**：`_pre_generate_wake_audio`（`:5863`）在启动时合成「我在，你说」WAV（`normalize_tts_pcm` 归一到 RMS 0.15，峰值 0.92，增益 0.75~2.40）→ 存 `/var/tmp/wake_response.wav` → SCP 到主控板 `/var/tmp/`；播放时优先 `_play_audio_file`，失败 `play_tts`。

---

## 10. 会话状态机（`conversation_session.py`）

纯规则模块，无 ROS/网络/音频依赖，同一把 `RLock` 保护所有状态变更。

### 10.1 状态与数据

- `phase`：`idle` → `acknowledging` → `listening` → `thinking` → `speaking` →（`listening` / `idle`）；
- `binding` / `activity`：身份绑定代次与活动代次（完成一次回复或绑定/打断时递增，用来让迟到结果失效）；
- `Candidate`：`id, binding, started_at, phase, reply, reference`（在声学起点申请）；
- `Reply`：`id, binding, user, text, ended_at, interrupted`；
- `WakeAttempt`：`id, binding, activity, phase, started_at, reference`；
- `AudioPhase`：有界 deque(128) 记录每个阶段的时间区间，用来把延迟到达的音频帧映射回它开始时的阶段/截止时间（`audio_context(onset)` / `candidate_rejection_reason(started_at)`）；
- 常量：`WAIT_SECONDS = 60.0`（聆听窗口默认）、`RECORD_SECONDS = 30.0`（单句录音上限）。

### 10.2 关键转换

| 方法 | 触发 | 规则 |
|---|---|---|
| `begin_candidate(started_at)` | VAD 语音开始 | 必须 `idle/listening/thinking/speaking` 且未过聆听截止；在 `_audio_phases` 找起始阶段；若期间存在 `speaking` 阶段起始 → 记入 `_interrupt_candidates` |
| `accept(candidate, text, embedding, ended_at, now)` | 声纹通过 + ASR 完成（多轮） | 校验 `candidate_current`（binding + ticket + user 非空）；`meaningful_text` 且（打断候选需 `interrupt_text_allowed`）；`stable_reference` 首次写入；若候选起始阶段是 `thinking` 且有旧 reply → 文本合并为原问题 + 补充；生成 `Reply`，phase → `thinking`，清 deadline |
| `playback_started(reply, now)` | 播放首个真实 PCM 前（`_multi_before_pcm`） | `reply_current` 且 phase 为 thinking/speaking；切 `speaking` 并记录 `_interrupt_candidates`（当前候选） |
| `reply_finished(reply, now, no_reply)` | 回复/TTS 结束 | `reply_current` 且 phase 为 thinking/speaking → `listen(ended_at or now)`（重新计时聆听窗口）；随后 `expire(now)` |
| `begin_wake(started_at)` | 多轮 KWS 命中 | 仅 `idle/listening/speaking`（**thinking 拒绝**，播放后不排队接管）；listening 已过 deadline 先 expire；创建 `WakeAttempt` |
| `bind(attempt, user, reference)` | 多轮唤醒核验通过 | 校验 `can_bind`（attempt 仍当前、phase 为 idle/listening）；清空候选/reply/wake；binding+1、activity+1；phase → `acknowledging` |
| `accept_wake_interrupt(attempt, now)` | 播放中唤醒词打断通过声纹 | 仅 `attempt.phase==speaking && phase==speaking`；清空 reply/候选/wake；activity+1；phase → `acknowledging` |
| `listen(now)` | 唤醒应答播放完 / 回复完成 | phase → listening，`deadline = now + listening_timeout_sec`（默认 60 s） |
| `expire(now)` | `_multi_tick`/各入口 | phase 为 listening、已过 deadline、且无候选/无 wake → phase idle，清 user/参考/deadline/reply/audio_phases |
| `reject(candidate, now)` | 处理失败/拒绝 | 删候选并 `expire(now)`（拒绝不刷新聆听窗口） |
| `reserve_wake_utterance(onset)` | 唤醒命中 | 移除同 onset 的候选，保证一个音频片段只走一条路（唤醒或 LLM） |

### 10.3 同步与状态镜像

- `_multi_sync_state()`（调用时必须持有 `session.lock`）：把 `session.phase` 镜像到 `self.listening`、`listening_timeout_at`，发 Dashboard `conversation_state`（含中文 detail：等待唤醒/等待您继续说话/正在生成回复/正在播报/唤醒成功）；phase 回 `idle` 时清空 `wake_speaker_embedding`、参考列表、`_wake_lock_ready`；
- 取消链条：`_tts_session_id`（TTS/播放）、`_wake_generation`（唤醒轮次）、`activity`/`binding`（会话代次）、`reply_current(reply)`。

---

## 11. 打断（Barge-in）

### 11.1 播放期间唤醒词打断（两模式都有）

- 单轮：播放期 KWS 命中 → `_wake_word_pending`；后续音频块里对唤醒音频做 8099 声纹与 `wake_speaker_embedding` 余弦：
  - 0~6 s 唤醒人轮次：≥ `ONE_WAKE_WAKE_GATE_THRESHOLD` 才打断（非唤醒人忽略、继续播）；
  - 旁人接管轮次：直接打断，不做声纹复核；
  - 低质量重唤醒提示期：直接重开新轮；
  - 打断后 `_stop_tts_playback()`、开启新轮唤醒流程；
- 多轮：`_multi_resolve_wake` 检测到 `attempt.phase == "speaking"`：声纹 ≥ 阈值 → `accept_wake_interrupt()` → `_stop_tts_playback()` → 打断事件（`interrupt reason=wake_word`）→ 播唤醒应答；否则丢弃该唤醒（迟到/不匹配）。

### 11.2 播放期间普通语音打断（仅多轮）

`_process_audio_data` 播放分支（`interaction_agent.py:2995` 起）：

1. 刚开播 1.2 s 内（`TTS_INTERRUPT_ECHO_SETTLE_SECONDS`）不响应语音打断（避开最强直响回声）；
2. VAD 为 1/2 时开始累积 `_interrupt_audio_buffer` / `_interrupt_raw_buffer`（最多 `TTS_INTERRUPT_VERIFY_SECONDS * 2 * SAMPLE_RATE * 2` 字节），超过 `TTS_INTERRUPT_VERIFY_SECONDS=0.6` s 后调用 `_verify_tts_interrupt_speaker(raw)`：
   - 声纹与当前会话参考余弦 ≥ `TTS_INTERRUPT_SPEAKER_THRESHOLD=0.35` → 通过；
   - 未通过：记 `_interrupt_retry_at = now + 0.8 s`（冷却），清空候选缓冲，继续播报；
3. 通过后：`_stop_tts_playback()`，把已缓冲的打断音频转入正式录音缓冲，`_barge_in_capture_active = True`，`_barge_in_capture_accept_audio_at = now + 0.35 s`（等已发出的播放排空）；
4. 打断收音端点（不靠 VAD，因为回声会让 VAD 一直处于说话态）：
   - `TTS_BARGE_IN_TAIL_VERIFY_SECONDS=0.6` 后每 0.6 s 对尾段做声纹复核（≥0.35 视为仍在说）；
   - 结束条件：总时长 ≥ `TTS_BARGE_IN_POST_CAPTURE_MAX_SECONDS=6.0`；或（见过尾段目标语音 && 接受后 ≥0.8 s && 距最后目标语音 ≥0.9 s）；或（没见过语音 && 起始后 ≥2.0 s）；
   - 结束后 `_finish_recording()` → 候选带 `trusted_barge_in=True`，后续 `process_audio`/`_multi_process_candidate` 跳过二次声纹门控（但多轮仍会分离）。
5. 回声防误触：`TTS_INTERRUPT_ECHO_SETTLE_SECONDS=1.2`、原始链路 `RAW_AUDIO_REF_GATE_RMS` 门控、`RAW_AUDIO_ECHO_DUMP` 诊断落盘。

### 11.3 回复抢占与取消

- 新一轮成功 `accept` 旧回复未播完 → `_stop_tts_playback()`（`_tts_session_id++`、关闭当前 LLM/TTS HTTP 响应、队列投 None、重置打断状态），旧回复标记 `interrupted` 或 `superseded`，旧工作线程在检查点退出；
- 正在 `thinking` 时用户补充 → `ConversationSession.accept` 合并为新问题，取消旧回复（`_stop_tts_playback`）；
- `_stream_llm_and_tts` 每处检查 `_stream_cancelled()`；取消后旧回复的迟到结果（ASR/LLM/TTS）全部丢弃。

---

## 12. 超时、上限与降级一览

| 项 | 单轮（`MULTI_TURN_ENABLED=0`） | 多轮（默认） | 实现位置 / 参数 |
|---|---|---|---|
| 唤醒后聆听窗口 | 6 s 唤醒人 + 6 s 旁人接管（共 12 s） | 60 s（每句结束重新计满） | `WAKE_COMMAND_TIMEOUT_SEC` / `BYSTANDER_TAKEOVER_TIMEOUT_SEC` / `LISTENING_TIMEOUT_SEC` / `WAIT_SECONDS` |
| 单句录音上限 | 12 s 硬限（打断收音 6 s） | 30 s（`RECORD_SECONDS`） | `_listening_monitor` / `_multi_tick` |
| 音频回调断流 | > 1.2 s（run.sh 2.0 s）强制结束 | 同上 | `AUDIO_CALLBACK_GAP_TIMEOUT_SEC` |
| 音频回调最小录音 | 0.35 s | 0.35 s + 能量/VAD 门 | `MIN_ASR_RECORDING_SECONDS`、`ASR_ENERGY_GATE_*` |
| 唤醒音频活动门 | 20 ms 帧 rms≥0.003 且 ≥2 帧 | 同上 | `WAKE_MIN_FRAME_RMS` / `WAKE_MIN_ACTIVE_FRAMES` |
| VAD 判端 | 深静音 800 ms / 浅静音 1200 ms | 同 | `silero_vad.py` / `INTERACTION_VAD_*` |
| ASR 请求 | 10 s 超时；空文本视为无有效结果并 reset VAD | 10 s 超时 | `_HTTP_SESSION.post(ASR_URL, timeout=10)` |
| 分离请求 | 交互 15 s / 唤醒 6 s | 交互 15 s | `SPEAKER_SEPARATION_TIMEOUT` / `WAKE_SEPARATION_TIMEOUT` |
| KB / 视觉 | 5 s / 2 s | 同 | `get_context` |
| LLM 请求 | 流式 timeout 60 s；非流式动作 30 s | 同 | `_stream_llm_and_tts` / `process_audio` |
| TTS | HTTP 首字节 8 s；首音频 45 s；下段 4 s；队列 30 | 同 | `request = (3, 8)`、`TTS_STREAM_FIRST_AUDIO_TIMEOUT_SEC`、`TTS_STREAM_NEXT_AUDIO_TIMEOUT_SEC` |
| 播放排空 | 0.15 s 后开放唤醒 | 同 | `TTS_SPEAKER_DRAIN_SEC` |
| 启动校验 | — | 多轮要求：wake_detector、vad(raw)、CosyVoice、MossFormer 分离、声纹可用；缺失即启动报错 | `_multi_validate_runtime` |

错误处理：

- 服务失败统一 `InteractionServiceError(service, detail)` → `_multi_report_error`（或单轮日志 + dashboard `interaction_error`）：`asr/voiceprint/separation/llm/tts/playback/queue/wake/overlap/startup`，并给用户可播报的中文解释；
- 失败原则：**不把未通过声纹/分离的音频送 ASR**；LLM/TTS 失败结束该回复并回聆听；旧回复的迟到结果丢弃；
- 降级：分离不可用 → 唤醒用原始音频 + SNR 门（≥13 dB）；TTS 流式失败 → `/tts/stream` → 整段 `/tts`；播报失败仍进入聆听；KB/视觉失败跳过上下文继续回答。

---

## 13. 记忆系统

- **ConversationMemory**（`interaction/conversation_memory.py`，SQLite）：
  - 表：`users(id,name,first_seen,last_seen,preferences,notes)`、`conversations(id,agent_id,user_id,user_name,role,content,timestamp,turn_id,reply_status)`、`memories(id,...,embedding,...)`；
  - `add_message(agent_id, user_name, role, content, turn_id)`、`get_history(agent_id, user)`（返回最近轮次，prompt 取最后 5 轮）、`set_reply_status(agent_id, user, turn_id, status)`；
  - DB 路径 `INTERACTION_AUDIO_DB_PATH`（默认 `robot/data/conversation_history.db`）；`AGENT_ID="robot_001"`；`MAX_CONVERSATION_TURNS=10`。
- **长期记忆**（`agent/durable_memory.py` + `interaction/memory_policy.py`）：
  - `LongTermMemoryWorker` 后台线程：每 3 句或等待 20 s 一批，送 LLM 提取 `{display_name, facts[], forget[]}` JSON，`parse_extraction` 严格校验每条 `evidence` 必须逐字来自原句；
  - `memory_policy.py`：`explicit_display_name`（只认明确自我介绍）、`valid_display_name`（黑名单）、`is_forget_request`、`memory_priority`，避免把问题/引用/第三人称当用户事实；
  - `_retrieve_relevant_memories` 用 `MEMORY_EMBED_URL /embed` 做向量检索，结果拼进 system prompt；
  - 多轮下每个用户独立 `_multi_histories`，身份切换不串历史。

---

## 14. 动作（Function Call / Motion）

- `interaction/motions.py`：预设动作表（如 `挥手:1002`、`握手:1003`、`比心:1007`、`敬礼:1013` 等，`area` 区分左手 1 / 右手 2 / 双手 3）+ 别名解析；
- `interaction/function_executor.py`：调 ROS 2 服务 `/aimdk_5Fmsgs/srv/SetMcPresetMotion`、`SetMcInputSource`；`get_tools_definition()` 给 LLM 的 action tool schema；
- 执行路径（默认关闭 `ROBOT_MOTION_ENABLED=0`、`INTERACTION_LLM_MOTION_ROUTING=0`）：
  1. **fast motion**：本地 `infer_motion_name`（含拼音纠错）命中明确动作 → 直接执行，跳过 LLM；
  2. **LLM tool call**：先非流式 `stream:false` + `tools`（`required`/`auto`），执行 `tool_calls` 后把结果作为 `role=tool` 消息追加，再走流式 LLM 生成回复；
  3. **内联提取**：回复文本里 `perform_motion("xxx")` 由 `_extract_inline_motion` 提取执行（同时从 TTS 文本中剥离）；
  4. 安全：`guard_unexecuted_motion_claim` 拦截模型未执行工具却声称「已经做过动作」的回复；`should_enable_motion_request` 只对明确请求路由动作。

---

## 15. 视觉与相机桥

- `services/robot_camera_bridge.py`：独立 Flask 服务（默认 `8090`），订阅 `CompressedImage`，按 `ROBOT_CAMERA_MAX_FPS=2` 缓存最新帧：
  - `GET /frame` → JPEG；`GET /frame/base64` → `{image_base64, timestamp, frame_count, format, health}`；`GET /health` → 状态；
  - 帧龄 > `CAMERA_MAX_FRAME_AGE_SEC=3 s` → 503（过期强制失效）；令牌校验 `INTERACTION_CAMERA_TOKEN`；
- 编排器只在 `get_context` 里 `GET VISION_URL /describe`（2 s 超时），拿到描述拼进 system prompt；视觉不参与唤醒、身份绑定、打断判断；
- 启动脚本可自动拉起相机桥并验证有新帧（`camera_bridge_control.py`），失败只影响视觉，不影响语音链路。

---

## 16. 诊断、可观测与测试

### 16.1 Dashboard 事件（`_emit_dashboard_event`，`:2017`）

- 队列 maxsize 200（满则丢最旧）+ `_dashboard_event_worker` 线程异步 `POST DASHBOARD_EVENT_URL`（timeout 0.2 s，失败静默）；
- 事件 `type` 含：`startup`、`conversation_state`（phase/user/binding/reply_id/timeout）、`utterance`（候选各阶段：diagnostic_stage、reason、asr_ms、latency 等）、`recording_start`/`recording_end`、`asr`、`ctx`、`llm`、`bot_ready`、`bot_segment`、`interrupt`、`speaker`、`wake`、`wake_voiceprint`、`listen`、`timeout`、`idle`、`interaction_error`、`action` 等。

### 16.2 逐句证据（`multi_turn_diagnostics.py`）

- `UtteranceDiagnostics`：每个候选/唤醒一个目录 `recording/multi_turn/<run_id>/binding_N/<kind>_<id>/`，内含 `mixed.wav`、`capture_processed.wav`、`source_N.wav`、`selected.wav`、`asr_input.wav`、`events.json`（阶段事件与配置快照）；
- 保留上限 `DIAGNOSTIC_MAX_UTTERANCES=500`（超限删最旧）；`SEPARATION_DEBUG_SAVE` 控制开关。

### 16.3 延迟与指标

- `_append_latency_metric`：`robot/data/latency_metrics_audio.jsonl`（`latency_report.py` 可生成报告）；
- 记录字段：`asr_ms`、`context_ms`、`llm_first_token_ms`、`first_segment_enqueue_ms`、`tts_first_byte_ms`、`audio_buffer_ready_ms`、`playback_pipeline_started_ms`、`first_speech_submit_ms`、`turn_complete_ms`、`segments`、`interrupted`、`stream_status` 等。

### 16.4 其它诊断

- 漏唤醒落盘：`recording/misses/`（待机 VAD 判句尾但 KWS 未命中，2 s 防抖）；
- 回声对照落盘：`RAW_AUDIO_ECHO_DUMP` 播放期 pre/post/ref 2 s WAV；
- 原始音频诊断日志：`INTERACTION_RAW_AUDIO_DIAG` 每 2 s 打印通道 RMS / ref_rms / ref 门控；
- `SAVE_ASR_AUDIO`、`SAVE_TTS_STREAM_AUDIO` 可选落盘。

### 16.5 测试与工具

- `robot/tests/`：离线单测（`python3 -m unittest discover -s robot/tests -p 'test_multi_turn*.py' -v` 等）：覆盖多轮状态机/超时、音频边界、逐句诊断、声纹门控、播放节拍（PcmPacer）、LLM 选项、长期记忆、回复线程、唤醒检测、TTS deadline、安全鉴权、部署检查、相机新鲜度；
- 现场诊断：`record_test_audio.sh`、`voiceprint_test.py`、`test_wake_speaker_windows.py`、`test_live_voiceprint_asr.py`、`run_separation_debug.sh`；
- 调优/实验脚本：`robot/tools/vad_ablation.py`、`wake_ablation.py`、`latency_report.py`、`rms_chain_diag.py`、`grab_lingxi_wav.py`；
- `container/`：Podman 镜像构建/运行脚本。

---

## 17. 关键参数速查（默认值以代码为准，现场会被 preset/private.env 覆盖）

| 参数 | 代码默认 / 文档基线 | 含义 |
|---|---|---|
| `INTERACTION_AUDIO_SOURCE` | `raw_lvqe` | 音频链路（raw_lvqe / raw_dfn3 / proc） |
| `INTERACTION_AUDIO_GAIN` | 50（run.sh 40） | ASR/唤醒共用对数压缩增益（VAD 用增益前音频） |
| `INTERACTION_WAKE_INPUT_GAIN` | 1.0（基线 1.5） | 唤醒额外线性增益 |
| `INTERACTION_WAKE_KEYWORDS_SCORE` / `_THRESHOLD` | 1.5 / 0.20（基线 score 300） | KWS 加分与触发阈值 |
| `INTERACTION_WAKE_MAX_ACTIVE_PATHS` | 4 | KWS 束宽 |
| `INTERACTION_WAKE_MIN_FRAME_RMS` / `_ACTIVE_FRAMES` | 0.003 / 2 | 唤醒音频活动门 |
| `INTERACTION_VAD_SPEECH_THRESHOLD` / `SILENCE_THRESHOLD` | 0.07 / 0.015（run.sh 0.10/0.05，preset 0.05/0.05） | Silero VAD 进入/退出语音阈值 |
| `INTERACTION_VAD_DEEP_SILENCE_THRESHOLD` / `_MS` | 0.01 / 800 ms | 深静音判端 |
| `INTERACTION_VAD_SHALLOW_SILENCE_MS` | 1200 ms | 浅停顿判端 |
| `INTERACTION_PRE_RECORD_ROLL_SEC` | 0.3 s | 预缓冲回补 |
| `INTERACTION_LISTEN_COOLDOWN_SEC` | 0.2 s | TTS 后冷却 |
| `INTERACTION_LISTENING_TIMEOUT_SEC` | 多轮 60 s / 单轮 6 s | 唤醒后聆听窗口 |
| `INTERACTION_BYSTANDER_TAKEOVER_TIMEOUT_SEC` | 6 s | 单轮旁人接管窗口 |
| `RECORD_SECONDS`（代码常量） | 30 s | 多轮单句录音上限（单轮 12 s 硬限在 `_listening_monitor`） |
| `MIN_ASR_RECORDING_SECONDS` | 0.35 s | 最短有效录音 |
| `ASR_ENERGY_GATE_*` | 0.0065 / 0.0051 / 0.0015 / 0.02 / 0.25 / 0.50 / 1 / 2 | 联合能量+VAD 防幻觉门 |
| `ONE_WAKE_WAKE_GATE_THRESHOLD` | 0.2（run.sh 0.5） | 唤醒人声纹门控（分离选源 / 打断） |
| `ONE_WAKE_IDENTITY_THRESHOLD` / `FALLBACK` | 0.30 / 0.20 | 唤醒身份匹配阈值 |
| `TTS_INTERRUPT_SPEAKER_THRESHOLD` | 0.35 | 语音打断声纹阈值 |
| `SPEAKER_BANK_THRESHOLD` / `MARGIN` | 0.50 / 0.10 | 库内他人声纹门控 |
| `TTS_MIN_CHARS_FIRST` / `REST` / `MAX_CHARS_PER_REQUEST` | 12 / 45 / 80 | 按句切分入队门槛 |
| `TTS_SENTENCE_PAUSE_MS` / `SHORT_PAUSE_MS` | 260 / 140 ms | 句间/分号停顿 |
| `TTS_STREAM_START_BUFFER_SEC` / `PUSH_BUFFER_SEC` | 0.20 / 0.25 s | TTS PCM 流缓冲阈值 |
| `TTS_STREAM_FIRST_AUDIO_TIMEOUT_SEC` / `NEXT_AUDIO_TIMEOUT_SEC` | 45 / 4 s | 首音频/下段 watchdog |
| `TTS_SPEAKER_DRAIN_SEC` | 0.15 s | 播放排空窗口 |
| `TTS_STREAM_SAMPLE_RATE` | 24000 Hz | 播放采样率 |
| `LLM_*` | model 由配置；temperature 0.7 / top_p 0.9 / max_tokens 500 / stream / timeout 60 s | LLM 请求参数 |
| `KB_URL` / `VISION_URL` 超时 | 5 s / 2 s | 上下文获取 |
| `SPEAKER_SEPARATION_TIMEOUT` / `WAKE_SEPARATION_TIMEOUT` | 15 s / 6 s | 交互/唤醒分离 |
| `WAKE_FAST_PATH_ENABLED` | 1 | 唤醒复检并行 + 先命中先回应 |

---

## 18. 对本地轻量版的可借鉴点与差异

### 可借鉴

1. **两级 VAD 判端**（`silero_vad.py`）：深 0.01 + 800 ms、浅 1200 ms，参数全部可调且写清实测依据；
2. **会话状态机与取消令牌**（`conversation_session.py`）：Candidate/Reply/WakeAttempt 票据 + `binding/activity` 代次 + `_tts_session_id`，让异步结果可安全作废、迟到结果不接管播放；
3. **TTS 三级流水线**：按 `。！？；` 切句、首段最短 12 字门槛、句子队列 → TTS 流 → 音频队列 → 按墙钟节拍发布，配合首音频/下段 watchdog 与排空窗口；
4. **按句切分 + thinking 过滤**（`<think>` 围栏 + 启发式标记）；
5. **唤醒链路工程质量**：音频活动门、复检、异步不阻塞音频回调、预生成唤醒应答；
6. **可观测性**：Dashboard 事件、逐句证据目录、延迟 JSONL、漏唤醒落盘；
7. **错误文案与不送未核验音频**的原则（失败不污染 ASR/记忆）。

### 与本仓库现状的差异（写进 `ref/README.md` 的对照）

| 环节 | x2 | 本仓库轻量版 |
|---|---|---|
| 音频源 | ROS 2 多通道采集 + AEC/DFN3/DFSMN，或思必驰 proc | 海康拾音器 G.722.1 16 kHz（`hk_mic_client`），无 AEC/降噪 |
| 唤醒 | sherpa-onnx KWS + 唤醒后分离/复检/声纹 | 本地 `KwsDecoder` + `KwsContextGraph`（已有），复检删减 |
| 句尾 | Silero VAD（两级判端） | 采用 Silero VAD（同参数思路，ORT 本地加载） |
| ASR | PC 端 SenseVoice 批量 HTTP `/asr`（流式已禁用） | 本地流式 zipformer2 `AsrDecoder`（480 ms、带标点） |
| 声纹/分离 | ERes2NetV2 + MossFormer2/WeSep | 不做（单用户） |
| LLM | OpenAI 兼容流式（8092 代理或直连） | 外部 Ollama `qwen3:4b`（同一 OpenAI 协议，HTTP 访问，项目内不部署） |
| TTS | CosyVoice2 HTTP 流式 PCM | sherpa-onnx 离线 TTS 输出 WAV |
| 播放 | ROS 2 `/aima/hal/audio/playback` + 音频焦点 | 先输出 WAV + Web 页面播放 |
| 外部接口 | Dashboard HTTP 事件 | Web SSE 观测页 + 可选 ROS 1 指令话题 |
