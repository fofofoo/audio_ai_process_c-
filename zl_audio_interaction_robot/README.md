# zl_audio_interaction_robot

面向海康拾音器单通道输入的**本地轻量语音交互助手**。在保留本仓库现有「采集（`hk_mic_client`）+ 前端 + KWS/ASR 模型部署（`audio_ai_process`）」的前提下，按 [x2-interaction-robot](../ref/x2-interaction-robot-详细调研.md) 的会话机制与 [LocalAI 5.3.1](../ref/LocalAI-5.3.1-详细调研.md) 的服务化接口 / 长连接做法，实现「唤醒 → 声纹绑定 → 多轮对话（LLM）→ 逐句 TTS → 浏览器播放回答 / 二次对话打断回答」的完整闭环。**除 LLM 走外部 Ollama 外，其余全部本地运行。**

> **状态**：设计阶段（规划中）。工程目录 `zl_audio_interaction_robot/` 已建，源码待实现；本文为该工程的 README / 设计稿。
> **参考调研**（仓库 `ref/` 目录）：[x2-interaction-robot-详细调研.md](../ref/x2-interaction-robot-详细调研.md) 记录 x2 的模块、链路、通讯协议、状态机、参数；[LocalAI-5.3.1-详细调研.md](../ref/LocalAI-5.3.1-详细调研.md) 记录 LocalAI 的协议族、通讯链路、SSE / 长连接、可观测性。
> **参考源码**（只读，不参与构建）：`ref/x2-interaction-robot-main/`、`ref/LocalAI-5.3.1/`、`ref/sherpa-onnx-master/`、`ref/robot_api_gateway/`。文中 x2 源码路径均相对 `ref/x2-interaction-robot-main/robot/`。

---

## 功能说明

1. **本地采集与前级处理**：海康拾音器（G.722.1，16 kHz 单声道）经既有 `hk_mic_client` 采集，先过本地流式降噪 NS（等长 16 kHz、固定延迟、可 `reset`），再分三路——LogFBank 前端供 KWS/ASR、Silero VAD 判句尾、NS 后增益前的线性音频供声纹。VAD 与声纹只看未增益音频，避免对数压缩抬高底噪或扭曲声纹（见「处理流水线」）。
2. **本地唤醒与声纹身份绑定**：既有 `KwsDecoder` 命中唤醒词后，用 1.5 s 唤醒缓冲提声纹，与本地用户库比对：匹配已有用户则绑定，否则注册 `用户_N` 并持久化；全程本地 ONNX + SQLite，不依赖 PC 端声纹服务（见「声纹与身份门控」）。
3. **流式 ASR 与两级端点检测**：既有 `AsrDecoder`（480 ms 块、带标点）持续解码，句中中间结果只显示、不送 LLM；Silero VAD 两级静音判端（深静音 800 ms / 浅停顿 1200 ms），句尾结算后再经声纹与文本门控（见「状态机」）。
4. **默认多轮对话、可切单轮**：默认多轮——一次唤醒后 60 s 聆听窗口连续追问（每句回复后重新计满），`thinking` 期新发言作为补充 / 纠正合并，`speaking` 期支持语音打断与唤醒词打断；可配 `single_turn` 回退为一句一唤醒 + 6 s 唤醒人 + 6 s 旁人接管窗口（见「会话级状态机」）。
5. **播放期打断**：`speaking` 期间 0.6 s 缓冲声纹核验（≥0.35）即打断 LLM/TTS 并通知浏览器停播，把打断内容直接录成下一句；唤醒词打断走声纹门控开新轮；单轮模式只允许唤醒词打断（见「句级候选 / 端点状态机」）。
6. **LLM 流式与按句 TTS**：通过 HTTP 访问外部 Ollama 的 OpenAI 兼容接口（SSE 流式），按 `。！？；` 切句（首段 ≥12 字、后续 ≥45 字）逐句送本地 sherpa-onnx 离线 TTS 合成 WAV，边生成边合成；过滤 `<think>` 推理段（见「功能矩阵」与「外部服务：Ollama」）。
7. **Web 观测页、浏览器播放回答与二次对话打断回答**：同进程 HTTP 网关提供单页页面 + SSE 事件流（状态、partial、最终用户句、声纹、回复增量、`audio_ready` WAV）+ WAV 播放 + 控制接口（`playback_done` 回执、停播、cancel）；SSE 带事件 id 续传与 `resync`（借鉴 LocalAI Chats 事件流，见「Web HTTP 网关」）。
8. **对话记忆与长期记忆**：SQLite 持久化对话历史（prompt 取最近 5 轮）、用户称呼与长期记忆；后台线程用 LLM 提取 `{display_name, facts, forget}` JSON 并逐字校验 `evidence`、按保守规则过滤；检索用 Ollama embeddings，接口不可用时降级为姓名 + 关键词匹配（见「对话记忆与长期记忆」）。
9. **可观测性**：进程内线程安全事件总线 + 最新状态快照；`/healthz`、`/readyz`、`/metrics` 观测端点；逐句诊断落盘（WAV + `events.json`）、延迟指标 JSONL（借鉴 x2 的逐句证据与延迟记录、LocalAI 的健康 / 指标端点）。
10. **可选 ROS 1 指令话题**：薄桥接节点只发低频事件 `/assistant/command`（句尾结算后的用户文本）与 `/assistant/state`（状态变化），不传 partial / LLM token 流（见「ROS 1 话题」）。
11. **云边协同扩展能力（架构预留，当前不开发）**：参考 x2 的「云端推理 + 本地必要组件」与 LocalAI 的服务化拆分，能力按「稳定接口 + local / remote provider」封装；当前全本地运行（仅 LLM 走外部 Ollama），后续向不同算力机型扩展时本地只保留唤醒、VAD / 端点、打断检测等必要组件，把 ASR、声纹 embedding、TTS、LLM 等高算力推理迁到云端，或按任务难度在本地执行与云端执行之间切换，上层会话编排与 Web 协议不变（详见「职责边界 → 运行约束」）。

**一句话亮点：单通道拾音器 + 本地唤醒 / ASR / 声纹 / VAD / TTS 的完整多轮语音助手，复用现有采集与模型部署，只把 LLM 放到外部 Ollama。**

---

## 系统组成

### 输入与外部依赖

| 输入 / 依赖 | 接入方式 | 说明 |
|---|---|---|
| 海康拾音器 | HCNetSDK 语音转发（`hk_mic_client`，G.722.1 解码 → 16 kHz 单声道 PCM） | 单通道，无扬声器回采（无 ref）、无多麦阵列 → 不做 AEC、不做目标说话人分离 |
| 外部 Ollama | HTTP：`/v1/chat/completions`（OpenAI 兼容，SSE 流式）、`/api/embeddings` | 项目内不部署，地址与模型名可配 |
| 浏览器 | 同进程 HTTP + SSE | 页面显示、WAV 播放、播放完成回执、打断停播 |

### 进程与 ROS 节点

| 包 / 进程 | 一句话职责 | 入口 / 话题 |
|---|---|---|
| `zl_audio_interaction_robot` 主进程（独立进程，可非 ROS） | 会话编排 + LLM / TTS 调度 + Web 网关（NS / VAD / 声纹 / TTS 推理调 `audio_ai_process`） | Web HTTP（默认端口 8088） |
| `catkin_ws/src/kws_asr_processor`（既有，保持原样） | 现有 ROS 1 双模式 KWS/ASR 节点，继续可用 | `/audio_ai/asr_text`、`/audio_ai/kws_event` |
| `catkin_ws/src/zl_audio_interaction_robot_bridge`（阶段 4，可选） | 薄 ROS 1 桥：事件总线 → 低频指令话题 | 发布 `/assistant/command`、`/assistant/state` |

### 算法库与模块

| 模块 | 状态 | 一句话职责 |
|---|---|---|
| `lib_hk_mic_client.so`（`hk_mic_client/`） | 已有，不改 | 海康音频采集、降采样、G.722.1 解码、LogFBank 前端、语谱图；见 [hk_mic_client/README.md](../hk_mic_client/README.md) |
| `lib_audio_ai_process.so`（`audio_ai_process/`） | 已有 + M0 接口冻结 | 现有 `KwsDecoder` / `AsrDecoder` / `KwsContextGraph` / `AsrSession` / `KwsAsrSession` / `BlockWorker` / 文本渲染；已新增并冻结 `Denoise` / `Vad` / `Voiceprint` / `Tts` 四个公共接口（当前直通 / 占位实现，模型阶段逐个接入）；见 [audio_ai_process/README.md](../audio_ai_process/README.md) |
| `lib_zl_audio_interaction_robot.so`（`zl_audio_interaction_robot/`） | 新建 | 端点 / 候选、声纹用户库与门控、会话状态机、Ollama 客户端、切句、对话 / 长期记忆、事件总线、HTTP / SSE 网关（模型推理统一调 `audio_ai_process`） |

### 目录结构（规划）

```
zl_audio_interaction_robot/
  CMakeLists.txt                  # SHARED 库 + 可执行入口；链接 hk_mic_client / audio_ai_process 安装产物；
                                  # install 到 3rd/zl_3rd/zl_audio_interaction_robot/{include,lib}
  README.md                       # 工程说明（本文件的工程版）
  include/                        # 公共头，平铺（与现有两库风格一致）
    assistant_config.h            # 配置：设备 / 模型路径、NS / VAD / 声纹阈值、多轮 / 单轮模式、Ollama URL+模型、HTTP 端口、输出目录、DB 路径
    event_bus.h                   # 线程安全事件总线 + 最新状态快照（Web / ROS 适配层读取）
    audio/endpoint_detector.h     # 候选 / 端点检测：VAD 帧 → 候选开始 / 句尾（预缓冲、上限、文本门控）
    audio/voiceprint_store.h      # 用户库（SQLite）：wake/avg/stable 模板、原子读写、维度校验
    llm/ollama_client.h           # 外部 Ollama /v1/chat/completions（OpenAI 兼容 SSE 流式，cpp-httplib）
    llm/sentence_splitter.h       # LLM 流式增量 → 按 。！？； 切句（首段最短字数门槛）
    memory/conversation_memory.h  # SQLite 对话历史 / 用户档案 / 长期记忆检索
    memory/long_term_memory.h     # 后台长期记忆提取 worker（LLM JSON + 证据校验）
    session/assistant_session.h   # 会话状态机 KwsIdle/Acknowledging/Listening/Thinking/Speaking 与多轮 / 单轮
    session/conversation_rules.h  # 纯规则（meaningful_text、interrupt_text_allowed、候选票据、阈值判断）
    web/http_gateway.h            # 参考 HttpBridge：静态页 + SSE + status / history / control / wav / voiceprints / 观测端点
  src/
    main.cpp                      # 参数、装配、主循环
    audio/endpoint_detector.cpp
    audio/voiceprint_store.cpp
    llm/ollama_client.cpp
    llm/sentence_splitter.cpp
    memory/conversation_memory.cpp
    memory/long_term_memory.cpp
    session/assistant_session.cpp
    session/conversation_rules.cpp
    web/http_gateway.cpp
  web/index.html                  # 单页观测 / 聊天页（无构建链，原生 JS + EventSource + <audio> + 停播 / 播放完成回执）
  third_party/                    # vendor：cpp-httplib.h、nlohmann/json.hpp、sqlite3.c / sqlite3.h（amalgamation 单文件）
  tests/                          # 会话 / 状态机 / Web 回放自检（离线 WAV 回放；模型级 A/B 在 audio_ai_process）
```

`audio_ai_process/` 规划新增（现有 KWS / ASR 接口保持不变；**NS / VAD / 声纹 / TTS 的推理与前后处理和模型级测试都放这里**）：

```
audio_ai_process/
  include/ + src/ 按功能子目录（安装时公共头仍平铺到 include/）：
    asr/          asr_decode、asr_session
    kws/          kws_decode、kws_context_graph、kws_asr_session
    vad/          vad：冻结接口 Vad（512 窗概率 + 0/1/2/3 状态 + 深 / 浅两级判端；当前能量门限占位）
    denoise/      denoise：冻结接口 Denoise（等长 16k、固定延迟、reset；当前直通占位）
    voiceprint/   voiceprint：冻结接口 Voiceprint（去直流 + 有界归一化 → 固定维 embedding；当前 192 维占位）
    tts/          tts：冻结接口 Tts（文本 → PCM / WAV，采样率可配；当前提示音占位）
    common/       block_worker.h、text_renderer
  tools/          # 模型下载 / 导出脚本与模型级离线 A/B 自检（NS / VAD / 声纹 / TTS：精度、RTF、延迟）
```

### 当前状态

- **可直接复用（现有部分不改）**：`hk_mic_client/` 采集与前端库、`audio_ai_process/` 模型处理库（现有 KWS / ASR 接口不变；四个模型接口已冻结并给出占位实现，模型与模型级测试按阶段补齐）、`catkin_ws/src/kws_asr_processor/` 现有 ROS 1 双模式节点。
- **新建 / 扩展**：`audio_ai_process/` 按阶段把 NS / VAD / 声纹 / TTS 的占位实现替换为真实模型并补模型级测试；`zl_audio_interaction_robot/` 新建会话编排 / Web 网关等（库 + 可执行 + Web 页）；可选 ROS 1 桥接包（阶段 4）。
- **离线资源（不入库）**：`weight/silero-vad/silero_vad.onnx`；`weight/ns/<降噪模型>.onnx`（阶段 0 定稿）；`weight/voiceprint/<声纹模型>.onnx`（阶段 0 定稿）；sherpa-onnx 中文 TTS 模型目录（阶段 3 选定）。
- **运行产物**：WAV 等写 `results/zl_audio_interaction_robot/`；持久化数据库 `data/zl_audio_interaction_robot/assistant.db`（对话 / 声纹 / 长期记忆，后续在 `.gitignore` 加 `/data/`）。

---

## 架构

### 依赖链

```
hk_mic_client（lib_hk_mic_client.so，已有：采集 + 前端）
    ▲
    │ 安装产物 3rd/zl_3rd/hk_mic_client/（含 HCNetSDK 头与运行库）
audio_ai_process（lib_audio_ai_process.so，已有 KwsDecoder / AsrDecoder；规划新增 NS / VAD / 声纹 / TTS 推理与前后处理）
    ▲
    │ 安装产物 3rd/zl_3rd/audio_ai_process/
zl_audio_interaction_robot（lib_zl_audio_interaction_robot.so + 可执行，新建）
    ├── 第三方：cpp-httplib、nlohmann/json、sqlite3（模型推理所用的 ORT / sherpa-onnx 由 audio_ai_process 承担）
    └── 可选：catkin_ws/src/zl_audio_interaction_robot_bridge（ROS 1 薄节点，阶段 4）
```

单向无环；编译顺序：`hk_mic_client` → `audio_ai_process` → `zl_audio_interaction_robot`（→ 可选 bridge）。

### 数据流

总体链路：

```
海康拾音器（G.722.1，16 kHz 单声道）
  → hk_mic_client 采集
  → 降噪 NS（audio_ai_process；候选见「降噪 NS 选型」，阶段 0 定稿）
  → LogFBank 前端（现有）→ KWS 唤醒（现有 KwsDecoder）→ 流式 ASR（现有 AsrDecoder，480 ms 块，带标点）
  → Silero VAD 判句尾 + 声纹门控
  → 外部 Ollama（qwen3:4b，HTTP/OpenAI 兼容，SSE 流式）
  → 按句切分（。！？；）→ sherpa-onnx 离线 TTS（audio_ai_process）合成 WAV
  → 浏览器 Web 页面实时显示并播放（可被语音 / 唤醒词打断）；可选 ROS 1 指令话题
  → 对话历史与长期记忆（SQLite）
```

音频前级与分支（顺序敏感，NS 在前、增益在后；括号内推理封装均在 `audio_ai_process`）：

```
HkSdkAudioClient.get_last_audio()（16 kHz mono int16，现有）
  → int16 → float [-1,1]
  → NS 降噪（audio_ai_process：流式、等长 16k→16k、固定延迟、reset()）
       ├─→ AudioPreprocess（LogFBank 80 维 → KWS / AsrDecoder，现有；后台 BlockWorker）
       ├─→ Silero VAD（audio_ai_process；NS 后、增益前，照 x2「VAD 看增益前」原则）
       └─→ 声纹提取（audio_ai_process；NS 后、增益前的线性音频；去直流 + 有界归一化）
```

- 解码在后台 Worker 线程（沿用现有 `BlockWorker` 模式）；特征块与 VAD / 句尾标记作为**同一条**队列 item 顺序投递，Worker 先消费完本句全部特征再产出 `user_final`；
- 事件总线只做「写快照 + 广播」；网关线程 / HTTP 线程只读快照，不阻塞解码；
- 浏览器负责播放：服务端 `audio_ready` 推送 WAV，浏览器 `POST /api/control` 回执 `playback_done`；打断时服务端发 `interrupt` 事件让浏览器停播。

**典型多轮交互**：

1. 用户说唤醒词 → KWS 命中 → 用唤醒音频提取声纹，匹配已有用户或注册新用户 `用户_N`，绑定本轮 speaker reference → 可选播放唤醒应答「我在，你说」→ 进入聆听（60 s 窗口）；
2. 用户说一句话，ASR 逐块产出文本（中间结果只显示），Silero VAD 检测到连续静音 → 判定句尾；声纹核验（与 reference 余弦）+ speaker bank 门控通过 → 文本有效（非纯语气词）→ 送外部 Ollama；
3. 回复流式返回，按句子切开逐句送本地 TTS 合成 WAV，经 SSE `audio_ready` 推给浏览器播放；
4. 播放期间用户说话（0.6 s 缓冲声纹核验 ≥ 阈值）或说唤醒词（声纹核验）→ 打断当前回复、浏览器停播、进入新一轮；
5. 回复播完后回聆听（重新计满 60 s）；聆听 60 s 无有效发言 → 回 KWS 监听并清绑定；
6. Web 页面通过 SSE 实时看到状态 / 识别文本 / 声纹状态 / 回复 / WAV；可选把最终用户文本发 ROS 1 `/assistant/command`。

### 节奏与频率

| 环节 | 节奏 / 频率 | 说明 |
|---|---|---|
| 海康采集（硬件） | G.722.1 协议帧 20 ms；SDK 解码固定 80 B 入 → 1280 B 出（640 个 PCM16 = 40 ms @16 kHz）；回调包长度任意 | 由现有 `hk_mic_client` 按 80 B 重新组帧后交付 16 kHz 单声道 PCM；客户端的取流上限 `max_stream_samples=40960`（2.56 s），调用间隔需短于此 |
| NS 降噪 | 等长流式，逐块处理 | 固定延迟，按 `delay_samples()` 计入时间轴 |
| Silero VAD | 每 512 样本（32 ms）一窗推理 | 一个音频块含多窗时按窗顺序输出 0/1/2/3 事件，不合并 |
| 唤醒 KWS | 每块特征前移 16 帧（160 ms），每块 4 个输出帧（40 ms/帧） | 现有 `KwsDecoder` chunk-8 口径；唤醒回填 100 帧 = 1 s |
| 流式 ASR | 每块前移 48 帧 = 480 ms，每块编码窗口 61 帧 = 610 ms | 现有 `AsrDecoder` 口径；句内 partial 只显示 |
| 候选预缓冲 / 录音上限 | 预缓冲 0.3 s；录音上限多轮 30 s / 单轮 12 s | 超出上限或断流 1.2 s 强制句尾（`truncated=true`） |
| TTS / SSE | 逐句合成一个 WAV，事件驱动（非定时） | 每句 `audio_ready` 一次；`reply_delta` 随 LLM 流；浏览器按 WAV 时长播放并回执 |
| 回填放大 | 唤醒时回填最近 100 帧特征（1 s，含唤醒词） | 唯一多帧累加，用于避免命令词开头被 chunk 边界吃掉 |

### 职责边界

- **分层（借 LocalAI 的「协议适配 → 中间件 / 事件 → 核心调用层」思路）**：输入 / 协议层（Web HTTP/SSE、可选 ROS 1 桥、Ollama 客户端）只做协议转换；编排层（`AssistantSession`、`EndpointDetector`、声纹门控、记忆、切句）只做状态与业务规则；音频 / 模型算法层（`hk_mic_client` 采集与前端 + `audio_ai_process` 的 KWS / ASR 及未来 NS / VAD / 声纹 / TTS 推理前后处理）不依赖 ROS / HTTP。
- **模型前后处理与测试归属**：NS / VAD / 声纹 / TTS 的推理与前后处理、模型级离线测试都在 `audio_ai_process/` 内（与现有 KWS / ASR 同库）；`zl_audio_interaction_robot` 只做编排与协议，不复制模型前后处理代码。
- **旧接口不变**：`hk_mic_client` 不动；`audio_ai_process` 现有 KWS / ASR 接口保留，只在其内新增模块；端点检测如需 ASR 输出信息，只做向后兼容的小扩展。
- **数据契约**唯一定义在 `zl_audio_interaction_robot/include/`；事件总线单写多读，解码线程写快照，网关线程只读。
- **时轴**：所有涉及时间的判定按**样本计数**计算（不读墙钟），离线回放 WAV 也能逐状态复现。
- **运行约束**：
  - 平台同时支持 x86_64 与 Jetson Orin NX（aarch64，ORT 1.18.0）；
  - 本地 / 无云端（当前阶段）：VAD、降噪、声纹、ASR、KWS、TTS 全部本地运行；**LLM 不在本项目内部署**，通过 Web / HTTP 访问外部 Ollama；
  - TTS 输出 WAV 文件 + 浏览器播放（不接本地声卡 / 机器人扬声器）；打断 = 服务端通知浏览器停播；
  - 硬件约束（海康单通道、无 ref、无多麦阵列）：**不做 AEC**（无回声参考）、**不做目标说话人分离**（单麦无法分音源）→ x2 的「分离选源 + 声纹」退化为「整段音频直接取声纹」；x2 唤醒后的分离复检 / 拼音选路删减。
- **云边协同扩展能力（当前不开发，架构预留）**：
  - **参考形态**：x2-interaction-robot 本身就是「云端推理 + 本地必要组件」架构（机器人端保留采集 / 唤醒 / VAD / 会话编排，声纹 / 分离 / 批量 ASR / TTS 在远端 PC 服务），本方案参考其能力划分与 LocalAI 的服务化 / 协议化拆分；当前阶段仍按全本地方案落地，**不开发云端推理与按难度路由调度**，只保留接口、配置与协议边界。
  - **本地必留（进程内 C++ 接口）**：采集、唤醒 KWS、VAD / 端点检测、打断检测、会话状态机、事件总线与 Web 网关等低算力、强实时或关系断网可用性的组件保持本地运行；向低算力机型扩展时可只保留这些必要组件，断网也能唤醒、判端、打断。
  - **可迁云端（统一接口后接 local / remote 实现）**：ASR、声纹 embedding、TTS、LLM 等高算力或可异步能力通过稳定接口调用，后续可替换为远端 HTTP / SSE（优先 OpenAI 兼容端点，如 `/v1/audio/transcriptions`、`/v1/audio/speech`）或 gRPC 适配器；当前除 LLM 走外部 Ollama 外均为本地实现。
  - **编排层只依赖接口**：`zl_audio_interaction_robot` 不直接写死某个本地推理类或全局单例；`audio_ai_process` 的 `Denoise` / `Vad` / `Voiceprint` / `Tts` 与 LLM 客户端、编排层调用都只依赖接口，配置预留 `provider = local / remote` 与 endpoint；按机型算力 profile 或任务难度 / 场景切换本地 / 云端执行，云端不可达时按配置回退本地或由状态机回落，不改会话编排与对外 Web 协议。
  - **接口化约束与开发顺序**：Web API 只作为对外 northbound 协议（浏览器 / 外部系统），实时热路径（采集 / NS / VAD / 唤醒 / 打断）不为了接口化改成进程内 HTTP 回环；新增能力统一遵循「先定义接口 / 契约 → 给本地实现 → 后续需要时补远端 adapter」，不要先起 HTTP 服务。

---

## 功能实现

### 功能矩阵

| 机制 | 本工程做法（详见后文 / 接口契约） | 参考来源 |
|---|---|---|
| 降噪 NS | 采集输出 16 kHz 单声道 PCM 先进流式 NS（等长、固定延迟、`reset`），再分送前端 / VAD / 声纹；候选见「降噪 NS 选型」 | x2 `raw_lvqe`/`raw_dfn3` 降噪环节；sherpa-onnx `OnlineSpeechDenoiser` |
| 唤醒与声纹绑定 | 本地 KWS（trie 约束束搜索 + 尾随 blank 触发 + 静音软重置）；命中后用 1.5 s 唤醒音频提声纹，匹配用户库或注册 `用户_N` | 现有 `KwsDecoder` + `KwsContextGraph`；x2 调研 §6 / §7.2 |
| 流式 ASR | 480 ms 一块（61 帧窗 / 前进 48 帧），贪心解码，带标点；句内中间结果只显示 | 现有 `AsrDecoder` |
| 端点检测（句尾） | Silero VAD 状态机 0/1/2/3 + 两级静音判端（深 0.01 + 800 ms / 浅 1200 ms）；语音阈值 0.07、静音阈值 0.015 | x2 `silero_vad.py`（x2 调研 §5.2） |
| 声纹门控 | 每句发言与 `session.reference` 余弦 ≥ 门控阈值；speaker bank 库内其他用户 ≥0.50 且领先 ≥0.10 拒绝；首句成功保存 stable reference；打断核验 ≥0.35；声纹预处理只做去直流 + 有界线性归一化 | x2 `VoiceprintRecognizer`、`speaker_bank_gate.py`、`stable_voiceprint.py`;调研 §7.2 |
| 多轮 / 单轮模式 | 默认多轮（聆听 60 s 每句重新计满、thinking 补充合并、speaking 打断）；单轮可配（一句一唤醒 + 6 s 唤醒人 + 6 s 旁人接管） | x2 `conversation_session.py`、`multi_turn.py`（调研 §10） |
| 打断（barge-in） | speaking 期间普通语音打断（0.6 s 核验 ≥0.35 → 取消 LLM/TTS → 通知浏览器停播 → 继续录本句，`trusted_barge_in` 跳过二次门控）；唤醒词打断走声纹门控；打断文本须满足最小有效词数 | x2 打断链路（调研 §11）；播放改由浏览器执行 |
| LLM 调用 | HTTP 访问外部 Ollama 的 OpenAI 兼容 SSE 接口；带会话历史、用户称呼、长期记忆与 system prompt | x2 的 LLM 流式调用（调研 §8；协议格式见调研 §2.3.4） |
| 回复切句 | 增量按 `。！？；` 切句，首段 / 后续最短字数门槛；逐句送 TTS 边生成边合成；流结束冲刷剩余文本 | x2（调研 §8.4） |
| TTS | sherpa-onnx 离线 TTS，按句合成 PCM 写 WAV，经 SSE 推给浏览器播放 | 本地新增；x2 为 PC 端 HTTP TTS 服务（调研 §9） |
| 会话状态机 | `KwsIdle → Acknowledging → Listening → Thinking → Speaking → Listening / KwsIdle`；多轮 / 单轮共用，差异见「会话级状态机」 | x2 `conversation_session.py`（调研 §10） |
| 对话记忆 | SQLite：对话历史（prompt 最近 5 轮）、用户称呼、长期记忆（后台 LLM 提取 JSON + 证据逐字校验 + 规则过滤） | x2 记忆系统（调研 §13） |
| 事件总线 | 进程内线程安全事件总线 + 最新状态快照；解码线程写、网关线程读，互不阻塞 | `robot_api_gateway` 的 `StateCache` / `HttpBridge` 分层 |
| Web 接口 | 同进程内嵌 HTTP：静态单页 + SSE 事件流（带 id 续传 / `resync`）+ 状态快照 + WAV 下载 + 控制接口 + 观测端点 | 接口风格参考 LocalAI 的 OpenAI 兼容面与 Chats 事件流（调研 §4.6 / §4.9 / §4.11） |
| ROS 指令桥接（可选） | ROS 1 薄节点只发低频事件：`/assistant/command`、`/assistant/state`；不传 partial / token 流 | `robot_api_gateway` 的 ROS 节点 + 网关模式 |

### 模型清单

| 用途 | 模型 | 状态 / 位置 |
|---|---|---|
| 唤醒 KWS | sherpa-onnx-kws-zipformer-zh-en-3M-2025-12-20（chunk-8，263 音素 token） | 已有：`weight/sherpa-onnx-kws-zipformer-zh-en-3M-2025-12-20/` |
| 流式 ASR | sherpa-onnx-x-asr-480ms-streaming-zipformer-transducer-zh-en-punct-int8-2026-06-05（zipformer2，T=61 / 前进 48 帧，带标点，5000 词表） | 已有：`weight/sherpa-onnx-x-asr-480ms-streaming-zipformer-transducer-zh-en-punct-int8-2026-06-05/` |
| 降噪 NS | **候选（阶段 0 离线 A/B 后定稿）**：sherpa-onnx Online GTCRN（`gtcrn_simple.onnx`，首选）/ Online DPDFNet / DFSMN ANS 48k（`dfsmn_ans48k.onnx`，x2 已验证备选） | 待引入：`weight/ns/`（不入库） |
| 端点检测 VAD | **暂定** Silero VAD v5.1 ONNX（`silero_vad.onnx`，512 样本窗，STATE_DIM=128） | 待引入：`weight/silero-vad/`（不入库），经现有 ORT 加载 |
| 声纹 | **候选（阶段 0 离线对比后定稿，同一 embedding 空间才可共用阈值）**：① x2 同款 FunASR ERes2NetV2（192 维，需自己导出 ONNX）；② sherpa-onnx 现成中文 ONNX：`3dspeaker_speech_eres2net_base_sv_zh-cn_3dspeaker_16k.onnx`、`3dspeaker_speech_campplus_sv_zh-cn_16k-common.onnx`、`wespeaker_zh_cnceleb_resnet34.onnx` | 待引入：`weight/voiceprint/`（不入库） |
| LLM | 外部 Ollama 服务（暂定 `qwen3:4b`），OpenAI 兼容接口 `http://<host>:11434/v1/chat/completions`；长期记忆检索用 `/api/embeddings`（可配） | **不在项目内部署**；地址与模型名配置可改 |
| TTS | sherpa-onnx 离线中文 TTS（VITS / Matcha / Kokoro 系，阶段 3 选定） | 待引入：模型放 `weight/`，sherpa-onnx 库放 `3rd/` |

> NS / VAD / 声纹 / TTS 的推理与前后处理代码统一放在 `audio_ai_process/`（模型权重仍在 `weight/`）；新工程只引用其接口。

不引入的模型 / 服务（x2 有、受硬件或本期范围限制）：AEC LocalVQE（海康单通道无 ref）、目标声源分离 MossFormer / WeSep、PC 端 SenseVoice ASR、CosyVoice / Kokoro TTS 服务、唤醒复检的拼音选路 ASR、视觉 / 知识库 / 动作 Function Call；DFN3 仅作降噪备选（资产许可 PENDING 且现成二进制仅 aarch64）。

### 处理流水线

**前提**：采集源是海康拾音器（G.722.1，16 kHz 单声道，`hk_mic_client`），没有扬声器回采（ref）通道，**AEC 做不了也不需要**（当前无本地播放设备、无回声）；本阶段只做**降噪 NS**，针对底噪 + 机器人运动噪声。运动噪声通常是非稳态、可能偏低频，需按现场录音实测选型（必要时先加简单高通 / 低切）。

**处理位置（模型前后处理封装归 `audio_ai_process`，编排归新工程）**：NS 放在 LogFBank 前端、VAD、声纹之前，**全局只有这一处**：

- NS / VAD / 声纹 / TTS 的推理封装与前后处理统一放在 `audio_ai_process`（与现有 KWS / ASR 同库），模型级离线 A/B 与自检也在该库；`zl_audio_interaction_robot` 只按流水线调用接口，不重复实现前后处理；
- 统一接口契约：`float32 @16k` 输入 / 输出等长、固定延迟（实现内部预垫零并对外暴露延迟样本数，便于估算时间轴 / 回填）、`reset()` 清流状态；模型可热替换 / 开关（配置 `ns.enable`、`ns.model`）；
- 降噪在增益前做；若沿用 x2 的对数压缩增益 `apply_asr_gain` 只给 ASR / KWS，不给 VAD / 声纹；
- 延迟计入整条链路（唤醒 / 句尾时延会叠加 NS 延迟），选型时一并评估。

### 降噪 NS 选型

候选对比（强调实时 + 轻量级）：

| 方案 | 形态 / 许可 | 体积 / 延迟 / 算力 | 与本项目的适配 | 结论 |
|---|---|---|---|---|
| **sherpa-onnx Online GTCRN**（`gtcrn_simple.onnx`） | 流式 ONNX；sherpa-onnx 发布（`speech-enhancement-models`）；在线 C API `OnlineSpeechDenoiser`（`Run`/`Flush`/`Reset`）；许可 / 体积 / 现场 RTF 待阶段 0 下载核对 | 帧级流式（按 `frame_shift` 喂块），16 kHz 原生；GTCRN 定位即轻量实时降噪；需实测 | 用现有 ORT 直接加载 ONNX + 参考 `online-speech-denoiser-gtcrn-impl.h` / `online-speech-denoiser-stft-impl.h` 写 STFT + 状态张量；或引入 sherpa-onnx C API | **首选候选**：低延迟、轻量、16k 直通，不需 48 kHz 重采样 |
| **sherpa-onnx Online DPDFNet**（`dpdfnet_baseline.onnx` 及 `dpdfnet2/4/8` 16 kHz 系列） | 流式 ONNX；在线 C API 同上；带 `attenuation_limit_db`（限制最大衰减，防把唤醒词压掉） | 16k / 8k / 48k 多规格；体积 / RTF / 许可待核对 | 同 GTCRN | **备选**：与 GTCRN 一起做离线 A/B |
| **DFSMN ANS 48k**（x2 默认，`dfsmn_ans48k.onnx`） | ONNX 6.05 MB，Apache-2.0，x2 机器人已实测；ModelScope 模型 + 导出脚本齐备 | 48 kHz 内部处理：16k↔48k soxr + 120 mel fbank + STFT/OLA；chunk 16 帧（320 ms），预垫 9770 样本 @16k（≈0.61 s 上界），RTF ≈0.10（单线程） | 需在 C++ 移植整套前 / 后处理（fbank 48k、STFT/OLA 1920/960、soxr 重采样、状态管理），移植量比 GTCRN 大；延迟也偏高 | **已验证备选**：效果 / 许可清晰，x2 现场跑过；可减小 chunk 换低延迟（算力升） |
| **DFN3 LADSPA**（x2 `raw_dfn3`） | Rust LADSPA 插件 48 MB（aarch64），模型 DeepFilterNet3；x2 资产许可 **PENDING** | 48 kHz 30 ms 块，预垫 60 ms，算法延迟 ~40 ms；live RTF≈0.17；纯噪声 -34 dB | 现成二进制仅 aarch64，x86_64 需自己重建；许可未闭环 | **不主选**，仅作对比基准 |
| **纯 DSP**（高通 / 低切、噪声门 / 自适应 expander、谱减法） | 无模型，微秒级；x2 已退役谱减 | 极轻、零延迟 | 只对稳态底噪 / 低频轰鸣有效，运动噪声（非稳态）处理能力有限 | **只作预处理或兜底**：可先测 100~200 Hz 高通基线 |

**推荐**：按「实时 + 轻量」优先，**首选 sherpa-onnx Online GTCRN，备选 DFSMN ANS 48k**；阶段 0 先用现场录音（静止底噪 / 运动噪声 / 说话+运动 / 说话+静止四类）做离线 A/B：比较降噪后波形 / 频谱、ASR 识别率、RTF 与延迟，再定稿模型与参数。若现场运动噪声有明显低频成分，同时做一个简单高通基线对比。所有方案都保持统一 NS 接口（等长、固定延迟、reset），替换模型不改上层编排。

### VAD 选型

| 候选 | 模型 / 接口 | 许可 | 窗口 / 延迟 | 体积 | 噪声鲁棒性 / 中文 | 集成方式与成本 | 结论 |
|---|---|---|---|---|---|---|---|
| **Silero VAD v5.1** | `silero_vad.onnx`（x2 同款，`assets.lock.json` 固定 sha256）；状态 `(2,1,128)` | MIT | 512 样本窗（32 ms）；有状态 RNN，帧级输出 | 2.3 MB | 通用场景成熟；x2 在机器人现场验证过，并配了深 / 浅两级判端（800/1200 ms） | 现有 ORT 直接加载 + 状态机（x2 `silero_vad.py` 可对照）；也可走 sherpa-onnx VAD C API | **暂定选型** |
| TEN VAD | `ten-vad.onnx`（sherpa-onnx 发布）；推荐窗 256 样本（16 ms） | 待核对 | 256 样本窗（16 ms），粒度更细 | 待核对 | 较新模型，已有 sherpa-onnx 适配；实测数据待补 | 同 Silero，ONNX + 状态；sherpa-onnx C API 支持 | 备选（若 Silero 在运动噪声下误触发偏多再测） |
| FireRed VAD | `fire_red_vad.onnx`（sherpa-onnx 发布），样本率由 metadata 给出 | 待核对 | 默认阈值 0.5 / 最短静音 0.25 s；窗长见模型 metadata | 待核对 | 中文场景常用，需现场验证 | 同上 | 备选 |
| WebRTC VAD | C 实现（GMM），10/20/30 ms 帧 | BSD | 10/20/30 ms 帧 | 无模型 | 噪声 / 远场下鲁棒性差，x2 已从 WebRTC VAD 换成 Silero | 集成轻，需随工程编 C 源码 | 不作主选 |
| FSMN-VAD | ModelScope `iic/speech_fsmn_vad_zh-cn-16k-common-pytorch`（FunASR） | 待核对 | 多为整段 / 段级输出，流式封装依框架 | 待核对 | 中文好，但依赖 FunASR runtime | 接入成本高（非纯 ONNX 单模型） | 不优先 |
| 能量 / 频谱门 或 解码器尾随 blank 端点 | 非独立 VAD | — | 零延迟 | 无 | 噪声下不可靠 | 零成本 | 只作辅助门控（「本段有语音内容」门、超时兜底） |

**结论**：暂定 **Silero VAD v5.1**（MIT、2.3 MB、32 ms 窗、x2 已验证两级判端、现有 ORT 直接加载）；接口保持 VAD 抽象，若现场对运动噪声 / 低信噪比误触发偏多，再替换为 TEN VAD 或 FireRed VAD 对比（只需换 ONNX 模型与窗长参数）。

### 状态机

状态机分三层、用事件衔接；所有涉及时间的判定都按**样本计数**计算（不读墙钟），离线回放 WAV 也能逐状态复现：

1. **帧级 VAD 状态机**（SileroVAD）：NS 后 PCM → 512 样本窗 → 0/1/2/3 四态 + 深 / 浅两级静音判端；
2. **句级候选发言 / 端点状态机**（EndpointDetector）：负责预缓冲、候选采集、句尾结算、文本门控与打断的起始判定；
3. **会话级状态机**（AssistantSession）：`KwsIdle → Acknowledging → Listening → Thinking → Speaking → Listening / KwsIdle`（多轮 / 单轮共用，差异见下文）。

#### 帧级 VAD 状态机（SileroVAD）

- 输入：NS 之后、增益之前的 16 kHz 单声道 PCM（float32；int16 先 /32768），块长任意；内部缓冲累计 `window=512` 样本（32 ms）后逐窗推理。
- 模型：Silero VAD v5.1 ONNX（`silero_vad.onnx`），维护 `state (2,1,128)` float32 + `sr=16000` 常量张量；`reset()` 清零 state / 样本缓冲 / 计时状态。
- 每窗输出：语音概率 `p ∈ [0,1]` + 状态 0/1/2/3。判定规则（照 x2 `robot/interaction/silero_vad.py`，时长改按样本计数）：

| 当前段 | 条件 | 输出 | 动作 |
|---|---|---|---|
| 非语音段 | `p ≤ speech_threshold (0.07)` | `0 静音` | — |
| 非语音段 | `p > speech_threshold` | `1 语音开始` | 进入语音段，清静音计时 |
| 语音段 | `p > silence_threshold (0.015)` | `2 语音持续` | 清静音计时（换气 / 字间浅停不算静音） |
| 语音段 | `p ≤ silence_threshold`，静音时长未达判端 | `2 语音持续` | 首次低于阈值时记 `silence_start`（样本计数），并维护静音窗内最低概率 `min_p` |
| 语音段 | `p ≤ silence_threshold`，`min_p ≤ deep_threshold (0.01)` 且静音时长 ≥ `deep_silence_ms (800)` | `3 语音结束` | 退出语音段，清静音状态 |
| 语音段 | `p ≤ silence_threshold`，静音时长 ≥ `shallow_silence_ms (1200)`（未触发深静音分支） | `3 语音结束` | 同上 |

说明：

- 深 / 浅两级判端依据（x2 实测）：字间换气概率约 0.02~0.05（浅停顿），句间 / 思考停顿会掉到 <0.01（深静音）；深静音 800 ms 判结束，浅停顿要持续 1200 ms 才判结束；
- 时长按样本算：`silence_samples = now_sample - silence_start`，门槛换算为 `deep_ms * 16`（800 ms = 12800 样本）/ `shallow_ms * 16`（1200 ms = 19200 样本），与回调抖动无关；
- 一个 chunk 含多个 512 窗时，按窗顺序产出事件序列（0/1/2/3 不合并丢事件）；
- **复位时机**：启动 / `start()`、暂停恢复、回复结束回到 `Listening` 后的冷却、断流恢复时 `reset()`；**唤醒进入 `Listening` 时不 reset**（连说唤醒词+命令时 VAD 可能已在语音段；reset 后首个 chunk 易误报——x2 经验）；
- VAD 在 `Thinking`/`Speaking` 期间也持续运行：`Listening` 用 `1/2/3` 驱动候选；`Speaking` 期间用 `1/2` 触发语音打断候选；
- 配置项：`vad.window=512`、`vad.speech_threshold=0.07`、`vad.silence_threshold=0.015`、`vad.deep_threshold=0.01`、`vad.deep_silence_ms=800`、`vad.shallow_silence_ms=1200`。

#### 句级候选 / 端点状态机（EndpointDetector）

候选（Candidate）是「一段语音从 VAD 1 到句尾」的票据：`{id, binding, activity, onset(声学时间), phase_at_onset, interrupt_candidate, 缓冲(NS 原始/增益后), asr_token_baseline, truncated}`。候选在 `Listening` / `Thinking` / `Speaking`（多轮）期间都可开始，用来支持连续追问、思考期补充纠正和播放期打断。

| 子状态 | 含义 | 进入动作 | 输出 / 迁移 |
|---|---|---|---|
| `CaptureIdle` | 等待语音开始 | 维护滚动预缓冲 `pre_roll=0.3 s`（NS 后 PCM） | VAD `1` 且会话 phase ∈ {`Listening`,`Thinking`,`Speaking`}、未在录音、且未被 `wait_vad_start` 屏蔽 → 开候选、`CaptureSpeech`；进入 `Listening` 时 VAD 已在语音段（`in_speech`）也直接进 `CaptureSpeech` |
| `CaptureSpeech` | 正在录这段候选语音 | 把预缓冲拼到句首；同时缓存两份音频：**NS 后、增益前**的线性 PCM（声纹用）与增益后 PCM（ASR 用）；记录 `asr_token_baseline`（当前 ASR token 计数，候选文本 = 此基线后的新增 token）；按音频块顺序把「本块 LogFBank 特征 + VAD 状态 / 句尾标记」作为**同一条** `BlockWorker` item 入队 | VAD `2` 继续；VAD `3` → 候选结束；录音到 `max_utterance`（多轮 30 s / 单轮 12 s）或音频回调断流 > `audio_gap_timeout (1.2 s)` → 强制结束（`truncated=true`） |

**句尾结算与门控（顺序固定）**：

1. **Worker 顺序屏障**：Worker 解码到带句尾标记的那一块、且该候选所有特征消费完，才把候选文本（基线之后的新增 token）交给候选处理器；主线程不直接读 ASR，避免半句结算；
2. **打断候选的起始核验**（`phase_at_onset == Speaking`，多轮模式）：在候选开始 0.6 s 后即可先做声纹核验，不等句尾；
3. **声纹门控**：候选音频（NS 后、增益前）经 `_prepare_voiceprint_audio` 后提 embedding，与 `session.reference`（`stable_reference` 优先，否则唤醒 embedding）余弦 ≥ `voiceprint.gate_threshold`（x2 代码默认 0.2、现场 preset 0.5；我们按现场标定）；低于阈值 → 拒绝（`speaker_mismatch`，不送 LLM / 记忆）；
4. **speaker bank 门控**：与库内所有用户参考比较，其他用户更匹配（最高分 ≥ 0.50 且领先已绑定用户 ≥ 0.10，仿 x2 `compare_speaker_bank`）→ 拒绝（`speaker_bank_other_user`）；
5. **文本门控**：文本为空 / 仅空白 / 纯语气词（嗯、啊、哦、噢…，类似 x2 `meaningful_text`）→ 丢弃（`utterance_discarded`），**不刷新聆听窗口**；打断候选另需 `interrupt_text_allowed`（≥3 个有效词 / units）否则拒绝；
6. **按 phase 处理**（见会话级状态机）：
   - `Listening`：接受新一句 → `Thinking`；
   - `Thinking`：补充 / 纠正 → 合并文本、取消旧 LLM 请求、重新生成（多轮）；
   - `Speaking`：打断当前回复 → 取消 LLM / TTS、通知浏览器停播 → 新一句进 `Thinking`（`interrupted=true`）。

**播放期语音打断（`Speaking`，多轮）**：

- 开播后 `echo_settle = 1.2 s`（x2 `TTS_INTERRUPT_ECHO_SETTLE_SECONDS`，用于避回声；浏览器播放且远离拾音器时可调小）内不响应普通语音打断；
- VAD `1/2` → 开始缓存打断候选音频，累积 `verify_seconds = 0.6 s` 后提取声纹与 `session.reference` 余弦 ≥ `interrupt_threshold = 0.35`：
  - 通过 → 取消当前 LLM / TTS 请求（session token 递增）、发 `interrupt` 事件（浏览器停播）、把已缓存的打断音频转正式候选（`trusted_barge_in=true`，后续句尾跳过二次声纹门控）、继续录到句尾（打断收音端点：接受后最少 0.8 s、尾段目标语音消失 0.9 s、未见目标语音 2.0 s、上限 6.0 s —— 照 x2 `TTS_BARGE_IN_*`）；
  - 未通过 → 丢弃候选，记 `retry_after=0.8 s` 冷却，继续播放；
- 唤醒词打断：`Speaking` 期间 KWS 命中 → 用 1.5 s 唤醒滚动缓冲提声纹，与 `session.reference` 余弦 ≥ `voiceprint.gate_threshold` → 通过则取消当前回复、发 `interrupt` 停播、按新唤醒处理（重绑 / 新 round → `Acknowledging`）；未通过忽略。

**单轮模式差异**（`session.mode=single_turn`）：只接受唤醒人录音（6 s 唤醒人窗口 + 可配的 6 s 旁人接管窗口，接管窗口跳过声纹门控）；录音上限 12 s；`Speaking` 期间只允许唤醒词打断（不做普通语音打断）；处理后直接回 `KwsIdle`。

**其它约定**：

- 冷却 `cooldown=0.2 s`：回复结束回到 `Listening` 后 0.2 s 内不触发新录音（音频仍进预缓冲），同时 `reset()` 一次 VAD 防残留；
- 唤醒后首句：进入 `Listening` 时若 VAD 已在语音段，直接 `CaptureSpeech`；并用唤醒回填环补最近 100 帧特征（1 s，含唤醒词，ASR 文本开头可能带唤醒词——与现有 `KwsAsrSession` 相同的折中）；
- 候选被拒绝后置 `wait_vad_start=true`（本轮 VAD=3 后清除），避免同一段语音反复开候选（照 x2）。

#### 会话级状态机（AssistantSession，多轮 / 单轮共用）

状态：`KwsIdle` / `Acknowledging` / `Listening` / `Thinking` / `Speaking`。

```
                 KwsHit（声纹绑定用户/注册；回填 100 帧；可选唤醒应答）
  KwsIdle ─────────────────────────────────────────────────────▶ Acknowledging
     ▲                                                              │ 应答播完/禁用应答
     │ 聆听超时（多轮 60 s 无有效句 / 单轮 6+6 s）或 Web cancel      ▼
     │                                                          Listening ◀──────────────┐
     │                                                          │   ▲                   │
     │                              有效候选（声纹+bank 门控通过）  │   │ 回复完成，重新计满   │
     │                                                          ▼   │                   │
     │                                  ┌─────────────────▶ Thinking ──首句 audio_ready──▶ Speaking
     │                                  │  thinking 补充合并（取消旧请求）                     │
     └──────────────────────────────────┴──── 播放期打断/唤醒词打断（取消旧回复） ──────────────┘
```

| 状态 | 职责 | 进入动作 | 事件 → 迁移 |
|---|---|---|---|
| `KwsIdle` | 唤醒监听 | 初始化 / 回到空闲时 `kws_decoder_.reset()` 清 beam / 状态；清 ASR 状态、回填环、候选、会话文本；发 `state=idle`。KWS 解码器吃特征；ASR 不跑；VAD 运行但不触发候选 | `KwsHit(keyword, prob)`：用 1.5 s 唤醒滚动缓冲（NS 后、增益前）提声纹 → 与用户库参考最大余弦 ≥ `voiceprint.identity_threshold`（x2 代码 0.30 / 回退 0.20，preset 0.50，待现场标定）则绑定已有用户，否则注册 `用户_N` 并持久化；记录 `session.reference = 唤醒 embedding`、`binding/activity` 递增、保存唤醒样本；`asr_decoder_.reset()` + 回填最近 100 帧；发 `wake` / `speaker` 事件 → 若 `wake_response.enable` 进 `Acknowledging`，否则直接 `Listening`（多轮设 `deadline = now + 60 s`，单轮设 6 s 唤醒人窗口） |
| `Acknowledging` | 唤醒应答（可选） | 浏览器播放 TTS 唤醒应答（预生成 / 缓存「我在，你说」WAV；`audio_ready` 推送）；不采集候选 | 浏览器回执 `playback_done`（或取 WAV 时长作超时兜底）→ `Listening`（多轮 `deadline = now + 60 s`；单轮 6 s + 6 s 旁人接管）；禁用应答时直接跳过 |
| `Listening` | 聆听用户一句 / 多轮追问 | 设 `deadline`（多轮 `now + 60 s`；单轮 `now + 6 s` 唤醒人窗口）；端点 `CaptureIdle`；冷却 0.2 s；ASR 持续解码；多轮下 KWS 也持续喂（用于聆听中重新唤醒绑定） | 候选有效（声纹 + bank 门控 + 文本门控通过）→ 接受新一句 `user_final` → `Thinking`（清 `deadline`）；多轮聆听中 `KwsHit` → 声纹重新绑定新用户 → `Acknowledging`（x2 行为：聆听期间新的有效唤醒可重新绑定）；`deadline` 到期且无进行中候选 → `KwsIdle`（清 binding / user / reference / 回填环 / ASR reset，发 `timeout`）；单轮：6 s 到点且无有效发言 → 若有旁人接管窗口开 6 s 接管窗口（跳过声纹门控），否则 → `KwsIdle`；Web cancel → `KwsIdle` |
| `Thinking` | LLM 流式生成 + 按句切分 + TTS 入队 | 发 `user_final` / `state=thinking`；记录请求与 session token；`OllamaClient` 调外部 Ollama `/v1/chat/completions`（SSE 流式）；按 `。！？；` 切句（首段 ≥12 字 / 后续 ≥45 字）逐句投 TTS；注入历史 5 轮 + 用户称呼 + 长期记忆 + system prompt | 首句 TTS WAV 完成（`audio_ready`）→ `Speaking`（LLM 流后台继续）；**多轮补充 / 纠正**：候选有效 → 文本合并为「原问题 + 用户补充或纠正（以最新要求为准）：新文本」、取消旧 LLM 请求、重新生成（留在 `Thinking`）；LLM 失败 / 超时（60 s）或空回复 → 发 `error`，回 `Listening`（重新计满）或 `KwsIdle`（单轮）；多轮 `KwsHit` 在 `Thinking` 中忽略（x2 `begin_wake` 不允许 thinking）；Web cancel → `KwsIdle` |
| `Speaking` | 逐句 TTS WAV 由浏览器播放 | 每句 sherpa-onnx TTS → WAV 写盘 → 发 `audio_ready`（含 WAV URL）；浏览器 `<audio>` 顺序播放 | 全部句子播放完成（浏览器 `playback_done` 回执，超时用 WAV 总时长兜底）且 LLM 流结束 → 发 `reply_done`（全文 + 句子列表）→ 多轮回 `Listening` 并 `deadline = now + 60 s`；单轮回 `KwsIdle`；**多轮打断**：语音打断（声纹 ≥0.35）→ 取消回复 / 停播 → 新候选 `Thinking`；唤醒词打断（声纹门控通过）→ `Acknowledging` / `Listening` 新轮；单轮：仅唤醒词打断（接管轮次免声纹核验），普通语音不打断；Web cancel → `KwsIdle` |

补充规则：

- **模式切换**：`session.mode` 配置 `multi_turn`（默认，对齐 x2 `MULTI_TURN_ENABLED=1`）/ `single_turn`（对齐 x2 `MULTI_TURN_ENABLED=0 + ONE_WAKE_ONE_TURN=1`：一句一唤醒 + 6 s 唤醒人 + 6 s 旁人接管、录音 12 s 硬限、严格唤醒词打断）。
- **解码器并行**：`KwsIdle` 只喂 KWS；多轮从 `Acknowledging/Listening` 起 ASR 与 KWS 并行吃特征（KWS 用于聆听重绑与播放期唤醒词打断）；单轮 `Listening` 期间不喂 KWS（x2 语义）。同一时刻文本结算只由 ASR 负责。
- `Thinking`/`Speaking` 期间音频仍流经前端并喂 ASR（保持时间轴连续，partial 只更新 UI）；回 `Listening` 时记录当前 token 数为基线，下一句只取基线之后新增的 token；
- LLM 流结束时，把未凑满门槛的剩余文本作为最后一句入队 TTS（与 x2 的 `final=True` 冲刷一致）；
- `Thinking`/`Speaking` 期间不计聆听超时；`Listening` 超时且无候选才回 `KwsIdle`；
- 回到 `KwsIdle` 时 `kws_decoder_.reset()`（避免旧状态立即重复触发）；VAD 不 reset；
- 取消 / 清空：Web `POST /api/control` 可在任意状态触发 cancel：递增 session token（丢弃迟到 LLM / TTS 结果）、关闭 HTTP 流、发 `interrupt` / `state` 事件、回 `KwsIdle`。

#### 状态机自检用例（阶段 1/2 必跑）

- **VAD**：纯静音序列全 0；语音段出 1→2…；语音后浅停顿 1.0 s 不结束、1.2 s 结束；深静音 0.8 s 结束（边界 ±1 窗）；`reset()` 后状态可复现。
- **候选 / 端点**：无语音不发 `user_final`；语音+静音正常 `user_final`；纯语气词文本被丢弃且不刷新聆听窗口；录音 30 s 截断（单轮 12 s）；音频断流 1.2 s 强制结束；句尾 Worker 顺序（该句特征全部消费后才产出 `user_final`）；声纹门控拒绝不送 LLM / 记忆；打断候选最小词数门。
- **多轮会话**：KWS 命中 → 声纹绑定 / 注册 → `Acknowledging` → `Listening`（回填 100 帧）；`user_final` → `Thinking` → 首句 `audio_ready` → `Speaking` → 播放完成回 `Listening` 重新计满 60 s；`Thinking` 补充合并文本并取消旧请求；`Speaking` 语音打断（0.6 s 核验）与唤醒词打断；聆听中 `KwsHit` 重绑；60 s 超时回 `KwsIdle`；Web cancel 从任意状态回 `KwsIdle`。
- **单轮会话**：唤醒人 6 s 窗口 + 旁人 6 s 接管窗口；12 s 录音硬限；`Speaking` 仅允许唤醒词打断；完成后回 `KwsIdle`。
- **离线 WAV 回放**：不依赖墙钟，可复现全部迁移。

### 声纹与身份门控

x2 的三处声纹门控与用户库机制照搬；模型改本地 ONNX（现有 ORT 双平台），**不依赖 PC 端 8099 服务**。

**模型候选（阶段 0 离线对比后定稿）**：

| 候选 | 来源 / 形态 | 维度 / 特性 | 与 x2 的阈值关系 | 说明 |
|---|---|---|---|---|
| FunASR ERes2NetV2（`iic/speech_eres2netv2_sv_zh-cn_16k-common`） | x2 PC 端同款（192 维）；需自己导出 ONNX | 中文 16k 通用声纹；x2 现场阈值经验 | 同模型空间，x2 阈值（身份 0.30/0.20、门控 0.2/0.5、打断 0.35）可作起点，仍需现场校准 | **优先离线对比**；导出与精度需验证 |
| `3dspeaker_speech_eres2net_base_sv_zh-cn_3dspeaker_16k.onnx` | sherpa-onnx 发布，现成 ONNX | 3D-Speaker ERes2Net base，中文 16k | 不同 embedding 空间 → 阈值必须重标定 | sherpa-onnx speaker-embedding C API 直接支持 |
| `3dspeaker_speech_campplus_sv_zh-cn_16k-common.onnx` | sherpa-onnx 发布，现成 ONNX | CAM++ 中文 16k 通用 | 不同 embedding 空间 → 阈值必须重标定 | x2 文档明确 CAM++ 与 ERes2NetV2 不可混用 |
| `wespeaker_zh_cnceleb_resnet34.onnx` | sherpa-onnx 发布，现成 ONNX | WeSpeaker 中文 CN-Celeb | 不同 embedding 空间 → 阈值必须重标定 | 备选 |

**离线对比方法**（阶段 0）：录现场多说话人音频（每人若干句、含运动 / 噪声条件），分别过 NS 后提 embedding，统计同人 / 异人余弦分布与 EER，比较三到四个模型后选定；阈值按目标 FAR / FRR 定，**不能跨模型复用阈值**（x2 文档明确 CAM++ 与 ERes2NetV2 的 192 维空间不兼容）。选定模型后把阈值写入配置。

**用户库（本地持久化）**：

- SQLite（与对话记忆同库 `data/zl_audio_interaction_robot/assistant.db`）：用户表（user_id / 显示名 / 时间）、声纹模板表（user_id、kind=wake/avg/stable、embedding float32 blob、维度、样本时长、时间）、实例元数据（model_id / 维度，加载时校验一致，不混用不同模型模板）；
- 首次唤醒未匹配到已有用户 → 自动注册 `用户_N`（N 递增）；唤醒样本保存为 wake 模板；首句有效发言成功后保存 `stable_reference`（不动唤醒样本）；写入采用 SQLite 事务，失败回滚。

**预处理**（照 x2 `_prepare_voiceprint_audio`）：

- 输入必须用 **NS 之后、增益之前** 的线性 PCM；**不能用 ASR 的对数压缩增益音频**（非线性压缩会扭曲动态、拉低相似度）；
- 处理：限幅 [-1,1] → 去直流 → 有界线性归一化（目标 RMS 0.03、增益上限 6、峰值上限 0.8）；空 / 静音返回失败；
- 输入时长：句级候选整段；唤醒绑定用 1.5 s 唤醒滚动缓冲（`wake_audio_rolling_buffer`，不写播放期）。

**三处门控（阈值全部配置化，待现场标定）**：

| 场景 | 音频 | 对比对象 | 阈值（x2 参考：代码默认 / 现场 preset） | 不通过行为 |
|---|---|---|---|---|
| 唤醒绑定用户 | 1.5 s 唤醒滚动缓冲 | 用户库所有参考模板（wake + stable）最大余弦 | 身份匹配 `ONE_WAKE_IDENTITY_THRESHOLD=0.30`，回退 `0.20`；preset 0.50（多轮取 `min(二者)`） | 不匹配则注册新用户 `用户_N`；声纹提取失败不绑定（发 `speaker` 错误） |
| 每句发言门控 | 候选整句（NS 后、增益前） | `session.reference`（`stable_reference` 优先，否则唤醒 embedding） | `ONE_WAKE_WAKE_GATE_THRESHOLD`：代码 0.2 / 现场 preset 0.5 | 拒绝候选（`speaker_mismatch`），不送 LLM / 记忆 |
| speaker bank | 同上 | 库里所有用户模板 | `SPEAKER_BANK_THRESHOLD=0.50`、`SPEAKER_BANK_MARGIN=0.10`（其他用户最高分 ≥0.50 且领先已绑定用户 ≥0.10 → 拒绝） | 拒绝候选（`speaker_bank_other_user`） |
| 播放期语音打断 | 打断前 0.6 s 缓冲 | `session.reference` | `TTS_INTERRUPT_SPEAKER_THRESHOLD=0.35` | 不打断、继续播放、0.8 s 后重试 |
| 播放期唤醒词打断 | 唤醒 1.5 s 缓冲 | `session.reference` | 同唤醒门控（`ONE_WAKE_WAKE_GATE_THRESHOLD`） | 忽略该唤醒 |

**单通道限制（与 x2 的差距）**：

- x2 的每句核验依赖「分离选源 → 声纹 → 二次门控」；我们单麦无法分离，只能对整句混合音频取一个 embedding——旁人插话 / 两人同时说话会拉低相似度导致拒绝（可接受），无法像 x2 那样固定选旁人源或做旁人接管轮次；
- x2 的唤醒复检（分离两路 + sherpa / pinyin 选路）无法照搬；唤醒仅靠 KWS 本身；
- 唤醒词绑定的音频含环境噪声 / 运动噪声，需现场标定身份阈值；NS 未就绪前声纹容易漂移；
- 声纹与对话记忆都按用户隔离；用户身份以自动注册的 `用户_N` 为准（与 x2 一致）。

### 对话记忆与长期记忆

- **ConversationMemory（SQLite）**：
  - 表：`users`、`conversations`（agent_id / user / role / content / timestamp / turn_id / reply_status）、`memories`（长期记忆 + embedding）；
  - `add_message`、`get_history`（LLM prompt 取最近 5 轮，DB 保留 10 轮 `MAX_CONVERSATION_TURNS`）、`set_reply_status`（complete / interrupted / superseded / failed）；
  - 每用户独立历史；切换绑定用户时切换历史；库路径 `data/zl_audio_interaction_robot/assistant.db`（与声纹库同库或同目录）。
- **长期记忆（后台线程，照 x2 `durable_memory.py` 思路）**：
  - 每 3 句或等待 20 s 一批，把用户确认发言送 LLM 提取 `{display_name, facts[], forget[]}` JSON（格式与校验见 x2 调研 §2.3.4 / §13）；
  - `parse_extraction` 严格校验每条 `evidence` 必须逐字来自用户原话（防 LLM 编造）；`memory_policy` 规则：只认明确自我介绍（`我叫…`）、姓名黑名单、忘记请求规则、保守过滤；
  - 事实类型 `name/preference/occupation/habit/interest/identity/explicit`，最多 12 条 / 批；同主题 key 更新替代旧值；
  - 检索：通过外部 Ollama 的 embeddings 接口（`/api/embeddings`，模型可配）存 / 查向量 top_k 3；接口不可用时降级为「姓名 / 称呼 + 关键词匹配」注入，不影响对话；
  - 注入 prompt：`## 当前用户信息`（称呼）、`## 长期记忆`（检索到的相关事实）。
- 记忆对 `Thinking` 期的合并不重复写（合并后新问题只存一次，照 x2 状态机）。

### 开关语义

| 开关 | 控制什么 | 关闭 / 切换影响 |
|---|---|---|
| `ns.enable`（默认开）/ `ns.model` | NS 降噪是否生效、用哪个模型 | 关闭后音频直通前端 / VAD / 声纹；换模型不改上层编排（接口等长、固定延迟、`reset`） |
| `wake_response.enable` | 唤醒应答「我在，你说」与 `Acknowledging` 状态 | 关闭则 `KwsHit` 后直接进 `Listening` |
| `session.mode` = `multi_turn`（默认）/ `single_turn` | 聆听窗口、打断策略、录音上限、超时回落 | 见「会话状态机」的单轮 / 多轮差异 |
| 可选 ROS 1 桥接 | `/assistant/command`、`/assistant/state` 话题 | 未启动桥接时仅 Web 输出 |
| `vad.*` / `voiceprint.*` / 打断参数 | 状态机与门控阈值（配置化，待现场标定） | 见「待定参数表」 |

---

## 接口契约

### Web HTTP 网关（同进程，默认端口 8088）

| 端点 | 方法 | 说明 |
|---|---|---|
| `/` | GET | 单页 HTML：状态、实时 partial、最终用户句、声纹状态、LLM 流式回复、历史、WAV 播放器、打断按钮 |
| `/api/events` | GET (SSE) | 事件流，事件名与载荷见下节；带 `id`、支持续传 |
| `/api/status` | GET | 当前状态快照（状态、用户绑定、最近文本、最近声纹结果、计数） |
| `/api/history` | GET | 对话历史（user / assistant 轮次、WAV URL 列表，可按用户过滤） |
| `/api/wav/<id>.wav` | GET | 某句 TTS 的 WAV 文件 |
| `/api/control` | POST | `start/stop` 监听、`cancel` 清空会话、`playback_done`（浏览器回执某句 / 整条回复播完）、`mode` 切换多轮 / 单轮（可选） |
| `/healthz` | GET | 存活检查（借鉴 LocalAI `/healthz`） |
| `/readyz` | GET | 就绪检查：模型已加载、DB 可写、数据源在线（借鉴 LocalAI `/readyz`） |
| `/metrics` | GET | Prometheus 文本指标（事件数、队列长度、丢块、延迟等；借鉴 LocalAI `/metrics`） |
| 后续可选 | — | OpenAI 兼容子集：`/v1/chat/completions`（代理 / 包装 Ollama）、`/v1/audio/transcriptions`、`/v1/audio/speech`、`/v1/models`（风格参考 LocalAI 协议族，见 LocalAI 调研 §3.1） |

### SSE 事件表与长连接规则

| 事件 | 触发时机 | 载荷 |
|---|---|---|
| `state` | 会话状态迁移 | `from`, `to`, `ts` |
| `wake` | KWS 命中 | `keyword`, `prob`, `ts` |
| `speaker` | 声纹绑定 / 门控 / 拒绝结果 | `status`（matched/registered/rejected/…）, `user`, `similarity`, `threshold` |
| `vad`（可选调试） | VAD 状态变化 | `state` 0/1/2/3, `prob` |
| `speech_start` | 候选进入 `CaptureSpeech` | `ts`, `phase`（listening/thinking/speaking） |
| `asr_partial` | ASR 每块新 token | `text`（本句增量 / 当前文本） |
| `user_final` | 候选句尾有效文本结算 | `text`, `duration_ms`, `truncated`, `interrupted` |
| `utterance_discarded` | 门控丢弃 | `reason`（empty/filler/speaker_mismatch/speaker_bank_other_user/too_short_interrupt/…） |
| `interrupt` | 播放期被打断 | `reason`（speech/wake_word）, `similarity` |
| `reply_delta` | LLM 流式增量 | `text` |
| `audio_ready` | 某句 TTS WAV 完成 | `reply_id`, `index`, `text`, `url`, `duration_ms` |
| `reply_done` | 全文 + 全部句子播放完成 | `text`, `sentences` |
| `timeout` | 聆听窗口到期回 `KwsIdle` | `seconds` |
| `error` | 服务 / 解码失败 | `stage`（asr/llm/tts/audio/voiceprint）, `message` |
| `resync` | 续传无法补齐 | 无载荷；客户端收到后拉 `/api/status` + `/api/history` 重建视图 |

长连接规则（借鉴 LocalAI Chats 事件流，具体数值待实现时定稿，见 LocalAI 调研 §4.6 / §4.9）：

- 每条 SSE 事件带递增 `id: <session>.<n>`；断线重连支持 `Last-Event-ID` 头或 `?after=<id>` 补发丢失事件；
- 服务端维护 ring 缓冲（建议 2048 事件 / 4 MiB，回合结束后保留 30 s）；无法补齐时发 `resync`；
- 定期发送 SSE 心跳注释防代理断连；慢订阅者落后时服务端关闭通道，客户端重连补读；
- 每会话并发 SSE 流上限（建议 8，超出返回 429）。

### 浏览器播放回答与二次对话打断回答握手

1. 服务端发 `audio_ready(reply_id, index, url, duration_ms, text)` → 页面 `<audio>` 顺序播放；
2. 页面在每条回复播放完后 `POST /api/control {"action":"playback_done","reply_id":...}`（服务端以 WAV 时长 + 余量作超时兜底）；
3. 冲突 / 打断时服务端发 `interrupt(reason)` + 对应 `state` → 页面立即停掉 `<audio>`。

### 外部服务：Ollama（HTTP）

- `POST http://<host>:11434/v1/chat/completions`（OpenAI 兼容，`stream: true` SSE）；请求体与 x2 调研 §2.3.4 相同的字段：

```json
{
  "model": "qwen3:4b",
  "messages": [
    { "role": "system", "content": "角色设定 + 当前用户信息 + 长期记忆" },
    { "role": "user", "content": "历史用户发言" },
    { "role": "assistant", "content": "历史模型回复" },
    { "role": "user", "content": "当前用户发言" }
  ],
  "temperature": 0.7,
  "top_p": 0.9,
  "max_tokens": 500,
  "stream": true
}
```

- `messages` 顺序：system → 最近 5 轮 user/assistant 历史 → 当前 user；system prompt 参照 x2 调研 §8.2 的约束（简短口语、纯中文、无 emoji / 列表 / 破折号、数字中文读法、禁止输出 `<think>` 等）。
- 流式响应按行解析 `data: {"choices":[{"delta":{"content":"..."},"finish_reason":null}]}`，以 `data: [DONE]` 结束；只取 `choices[0].delta.content` 与 `finish_reason`。请求超时 60 s。`<think>...</think>` 之间的推理文本不送 TTS（对齐 x2 的 thinking 过滤）。
- 长期记忆向量：`POST /api/embeddings`（模型可配）；不可用时降级，不影响对话。
- 失败处理：LLM 失败 / 超时 / 空回复 → 发 `error`，按会话状态机的失败分支回落。

### ROS 1 话题（可选，阶段 4）

| 话题 | 类型 | 方向 | 频率 | 语义 |
|---|---|---|---|---|
| `/assistant/command` | `std_msgs/String` | 发布 | 每句一次（句尾结算后） | 最终用户文本；不传 partial / token 流 |
| `/assistant/state` | `std_msgs/String` | 发布 | 状态变化时 | `idle / acknowledging / listening / thinking / speaking` |

两个话题均为 `std_msgs/String`：不带 header 时间戳（接收方以到达时间计），无坐标系 / 无效值语义；只在句尾结算 / 状态变化时发布，不发心跳空帧。Web SSE 事件同理为事件驱动（见「SSE 事件表与长连接规则」）。

---

## 构建与部署（规划）

- **平台与依赖**：x86_64 → ORT 1.23.2；aarch64（Jetson Orin NX）→ ORT 1.18.0；CMake ≥ 3.10、C++17、SHARED 库 + 可执行入口。`audio_ai_process` 新增 NS / VAD / 声纹 / TTS 推理前后处理（ORT / sherpa-onnx 依赖归该库），安装到 `3rd/zl_3rd/audio_ai_process/`；`zl_audio_interaction_robot` 安装到 `3rd/zl_3rd/zl_audio_interaction_robot/{include,lib}`，只链接 `hk_mic_client` / `audio_ai_process` 的安装产物。
- **编译顺序**：先 `hk_mic_client` → `audio_ai_process`（含新增模型模块）→ `zl_audio_interaction_robot`（沿用仓库现有两库的构建与安装口径）；可选 ROS 1 桥接包随 `catkin_make` 编译。
- **third_party vendor**：`cpp-httplib.h`、`nlohmann/json.hpp`、`sqlite3.c / sqlite3.h`（amalgamation 单文件）放 `zl_audio_interaction_robot/third_party/`。
- **离线模型（不入库）**：`weight/silero-vad/silero_vad.onnx`、`weight/ns/<降噪模型>.onnx`、`weight/voiceprint/<声纹模型>.onnx`、sherpa-onnx 中文 TTS 模型目录；下载 / 导出脚本与模型级 A/B 自检放 `audio_ai_process/tools/`。
- **外部依赖**：Ollama 服务可达（阶段 0 用 `curl` 验证 `/v1/chat/completions` SSE 与 embeddings 接口）。
- **文档同步**：实现 NS / VAD / 声纹 / TTS 模块时同步更新 `audio_ai_process/README.md`（库层 README 只写算法边界 / 接口 / 参数 / 已知缺陷）。

## 运行（规划）

- 配置项（`assistant_config.h` / 配置文件）：设备参数、模型路径、NS / VAD / 声纹阈值、`session.mode`、Ollama URL 与模型、HTTP 端口（默认 8088）、输出目录 `results/zl_audio_interaction_robot/`、DB 路径 `data/zl_audio_interaction_robot/assistant.db`。
- 启动主进程后加载模型 → 打开 Web 网关；浏览器访问 `http://<host>:8088/` 查看状态并播放。
- 现有入口（`test_mic_kws_asr.out`、`kws_asr_processor` ROS 节点）保持可用，不受新工程影响。
- 具体命令与 launch 参数待源码落地后补全。

---

## 分阶段实施计划

**阶段 0：准备与离线选型（模型级前后处理与 A/B 测试归 `audio_ai_process`）**
- 下载 Silero VAD v5.1 ONNX 到 `weight/silero-vad/`；
- 下载降噪候选模型（GTCRN / DPDFNet / DFSMN）到 `weight/ns/`，分别用 x2 的 Python 参考脚本试跑；
- 下载声纹候选模型（FunASR ERes2NetV2 导出 ONNX、sherpa-onnx 的 ERes2Net base / CAM++ / WeSpeaker）；用现场录音做**离线 A/B**：
  - 降噪：静止底噪 / 运动噪声 / 说话+运动 / 说话+静止四类录音 → 波形 / 频谱、ASR 识别效果、RTF、延迟 → 定稿 NS 模型；
  - 声纹：多说话人多句录音（含运动 / 噪声）→ 同人 / 异人余弦分布、EER → 选模型并标定阈值；
- 模型下载 / 导出脚本与 A/B 自检放 `audio_ai_process/tools/`；
- vendor `cpp-httplib`、`nlohmann/json`、`sqlite3` amalgamation 到 `zl_audio_interaction_robot/third_party/`；
- 确认外部 Ollama 服务可达（`curl` 验证 `/v1/chat/completions` SSE 与 embeddings 接口，默认模型 `qwen3:4b`，地址 / 模型可配）。

**阶段 1：音频前级 + 核心文本闭环**
- `audio_ai_process` 新增模型封装：`Denoise`（阶段 0 选中的模型）+ `Vad`（Silero VAD）+ `Voiceprint`（声纹预处理 + embedding 推理），及其前后处理与模型级自检 / 离线 A/B 测试；
- 新工程侧 `EndpointDetector` + `AssistantSession` 骨架：接入 `HkSdkAudioClient` 输出之后、`AudioPreprocess` 与 VAD / 声纹之前；按「状态机」实现候选 / 端点与基础会话状态机（先做 `KwsIdle`/`Listening`/`Thinking` 文本闭环），跑「状态机自检用例」基础项（离线 WAV 回放可复现）；KWS 唤醒 → ASR 流式 → VAD 句尾 → 最终文本；不接 LLM 前先打印 `[用户] …`；
- `OllamaClient`：OpenAI 兼容 SSE，流式打印 `[助手] …`；支持 system prompt、历史消息；
- `VoiceprintStore` + 门控：SQLite 用户库、唤醒绑定 / 每句门控 / 打断核验接口（阈值配置化），embedding 由 `audio_ai_process` 提供；
- 验证：对着设备说唤醒词 + 一句话，终端看到完整文本与流式回复；测判端延迟与首 token 延迟；基础自检用例全过。

**阶段 2：多轮 + 声纹 + 记忆（完整对齐 x2）**
- 补齐会话状态机 `Acknowledging` / `Speaking` 与多轮续听、聆听中重新唤醒绑定、`Thinking` 补充合并、`Speaking` 语音打断（0.6 s 声纹 ≥0.35）/ 唤醒词打断、speaker bank、stable reference；实现单轮模式配置（6+6 s 旁人接管、12 s 录音硬限、严格唤醒词打断）。
- `ConversationMemory` + `LongTermMemoryWorker`：SQLite 对话历史、用户称呼、长期记忆提取（LLM JSON + 证据校验 + memory_policy 规则）与检索（Ollama embeddings，可降级）。
- 验证：多轮 / 单轮 / 打断 / 声纹自检用例全过；用现场录音验证门控拒绝 / 放行行为；多轮连续 3~5 轮对话与记忆落库。

**阶段 3：TTS + Web**
- `audio_ai_process` 新增 `tts_*`：sherpa-onnx 离线 TTS 文本前端 + 推理（x86_64 / aarch64 都要可编）与前后处理测试；新工程 `SentenceSplitter` 把 LLM 增量切句逐句调用合成；WAV 落 `results/zl_audio_interaction_robot/`。
- `HttpGateway` + `web/index.html`：SSE 推状态、partial、最终文本、声纹、回复增量、`audio_ready`；页面 `<audio>` 播放并回执 `playback_done`；`interrupt` 事件让页面停播；`/api/control` 支持 cancel / playback_done；补齐 `/healthz`、`/readyz`、`/metrics`、SSE 续传 / `resync`。
- 验证：浏览器打开页面完成完整多轮对话（含打断）；无云环境运行正常。

**阶段 4：ROS 1 桥接 + 健壮性**
- 参考 `robot_api_gateway` 写可选 ROS 1 薄节点（`/assistant/command`、`/assistant/state`）。
- LLM / TTS 失败降级与超时、取消 / 清空、旧回复迟到结果丢弃、断流强制句尾、Web cancel。
- 验证：roslaunch 后 `rostopic echo /assistant/command` 看到最终句；多轮连续问答与打断恢复。

---

## 参考项目取舍与差异

### x2-interaction-robot（主参考，删减式改造）

x2 是 Python + ROS 2（Humble）的完整语音交互模块：机器人端做采集、AEC / 降噪、本地唤醒、VAD 与会话编排，独立 PC 端提供分离、声纹、批量 ASR、TTS、知识与视觉服务。**PC 端服务（interaction-pc）不在本仓库**，只参考机器人端调用逻辑；完整拆解见 [x2-interaction-robot-详细调研.md](../ref/x2-interaction-robot-详细调研.md)。

**借鉴（值得照搬机制的）**

| 位置（x2 源码，相对 `ref/x2-interaction-robot-main/robot/`） | 借什么 | 调研章节 |
|---|---|---|
| `interaction/silero_vad.py` | Silero VAD 封装为 0/1/2/3 状态机；两级静音判端（深 0.01 + 800 ms / 浅 1200 ms）；阈值与时长可调；`reset()` 清状态 | §5.2 |
| `agent/conversation_session.py` | 纯规则会话状态机（idle / acknowledging / listening / thinking / speaking）；候选票据 + `binding/activity` 代次；`meaningful_text`、`interrupt_text_allowed`；单调音频时钟 | §10 |
| `agent/multi_turn.py` | 多轮候选流水线：候选票据 → 声纹 / speaker bank → 批量 ASR → `session.accept`（thinking 补充合并、speaking 打断）→ 回复队列；VAD 3 结束录音、超时强制结束 | §7.2 / §10.2 |
| `agent/interaction_agent.py` | VAD 分发（1 开始、2 累积、3 结束、预缓冲回补）；`_finish_recording` 本地内容门控；`VoiceprintRecognizer` / `_prepare_voiceprint_audio`；打断复核与打断收音端点；LLM 流式 + 按句切分（`。！？；`、首段门槛）+ thinking 过滤；Dashboard 事件 | §5 / §7 / §8 / §11 / §16 |
| `agent/dfsmn_ns.py`、`agent/dfsmn_bench.py` | DFSMN ANS 48k 流式降噪可运行参考（降噪备选） | §5.1 + 本文「x2 的 AEC / 降噪实现摘要」 |
| `agent/dfn3_denoiser.py`、`tests/dfn3_denoise/` | DFN3 LADSPA 降噪封装与实测数据（仅作对比基准） | §5.1 |
| `agent/stable_voiceprint.py`、`speaker_bank_gate.py` | 稳定声纹模板（原子写）与库内他人门控（0.50 / 裕度 0.10） | §7.2 / §13 |
| `interaction/conversation_memory.py`、`agent/durable_memory.py`、`interaction/memory_policy.py` | SQLite 对话历史 / 用户档案 / 长期记忆；LLM 提取 JSON + 证据逐字校验；姓名 / 忘记 / 优先级规则 | §13 |
| `wakeword/detector.py` | sherpa-onnx `KeywordSpotter` 流式唤醒用法（补短静音收尾、流重置边界） | §6.1 |
| `agent/config.py` | 服务地址集中配置、全部支持环境变量覆盖 | §2.1 |
| `docs/cn/architecture.md`、`docs/cn/interfaces.md` | 交互时序、会话模式、降级策略、HTTP / ROS 接口契约的写法 | §2 / §3 |
| 安全约定 | LLM 文本不直接驱动机器人动作（`guard_unexecuted_motion_claim`），动作意图单独校验 | §8.3 / §14 |

x2 对外的 HTTP JSON 与 ROS 2 消息 / 服务字段完整格式见调研 §2.3 / §2.4（本项目只借「契约写全」做法，协议体系不同）；关键参数速查见调研 §17。

**删减（受硬件或本期范围限制不做）**

| x2 组件 | 删减理由 |
|---|---|
| LocalVQE AEC（`lvqe_aec.py`）与 `raw_lvqe` / `raw_dfn3` / `proc` 三路音频、参考通道回声门 | 海康拾音器是单通道、无扬声器参考通道（ref），无法做 AEC；本阶段不接本地播放设备。降噪（NS）保留；播放打断改由浏览器停播实现 |
| MossFormer / WeSep 目标说话人分离、唤醒后分离复检与拼音选路双路 ASR | 单麦无法分音源；声纹改为整段音频直接提取 |
| PC 端批量 ASR（SenseVoice `/asr`）与已禁用的流式 ASR 代码 | 用本地已有流式 zipformer2 `AsrDecoder` 替代 |
| PC 端 TTS 服务（CosyVoice 3 ONNX / Kokoro，`/tts`、`/tts/stream`、`/tts/pcm_stream`） | 换本地 sherpa-onnx 离线 TTS，输出 WAV |
| ROS 2 音频订阅 `/aima/hal/audio/capture` 与播放 `/aima/hal/audio/playback`（aimdk 消息） | 项目是 ROS 1 + 海康采集；播放改浏览器 |
| 视觉上下文、知识库、动作执行（Function Call）、Dashboard 前后端与诊断录像 / 延迟报告 | 本期范围外；Web 观测页保留为简化版 SSE |

### LocalAI 5.3.1（服务化接口与长连接参考）

LocalAI 是 Go 编写的单体 AI 网关：对外兼容 OpenAI / Anthropic / Ollama / ElevenLabs / Jina 与原生 REST，对内每个模型一个 gRPC 后端进程，另有分布式（PostgreSQL + NATS + tunnel + P2P）、MCP、Add-on、Studio、Collections 等。完整拆解见 [LocalAI-5.3.1-详细调研.md](../ref/LocalAI-5.3.1-详细调研.md)。**只借模式不借实现**，不引入 Go 生态。

**借鉴**

| 借鉴点 | 内容 | 调研章节 | 在本工程的落点 |
|---|---|---|---|
| 协议分层 | 入口协议适配（OpenAI / 原生）→ 统一中间件（模型解析 / 路由 / 准入 / PII / 用量）→ 核心调用层 → 后端 | §3.2 / §4.2 / §6.1 | 本工程分「HTTP/SSE/ROS 协议层 → 事件总线 / 会话编排 → 模型算法层」；协议与编排解耦 |
| Realtime pipeline 语音链路 | 模型 YAML `pipeline: {vad, transcription, llm, tts}`；逐级流式（LLM / TTS / 转写 / `clause_chunking`）；会话启动前并行 warm-up；按阶段 failover | §2.1 / §4.6 / §6.2 | 与本工程「VAD → ASR → LLM → 按句 TTS」及打断链路同构，用作状态机与事件命名的对照；不照搬 Realtime WS / WebRTC 协议 |
| SSE / 长连接工程 | 事件 `id: <run>.<n>` 续传（`Last-Event-ID` / `?after=`）；ring 缓冲 2048 事件 / 4 MiB、回合结束保留 30 s；无法补齐发 `resync`；心跳注释；每用户每会话并发流上限（超出 429） | §4.6 / §4.9 | 直接用于本工程 `/api/events`（见「SSE 事件表与长连接规则」） |
| 可观测性 | `/healthz`、`/readyz`、`/metrics`、trace 存储、后端日志流、`/.well-known` + `/api/instructions`（机器可读接口说明） | §4.11 / §6.6 | 本工程取 `/healthz`、`/readyz`、`/metrics` + 逐句证据 / 延迟 JSONL（与 x2 一致） |
| OpenAI 兼容协议面 | `/v1/chat/completions`、`/v1/audio/transcriptions`、`/v1/audio/speech`、`/v1/models` 等端点风格 | §3.1 | 作为本工程「后续可选」OpenAI 兼容子集的端点参考 |
| 独立后端进程边界 | 每模型独立 gRPC 进程、动态端口、`LoadModel / LoadProgress / Free`、gRPC bearer、父进程死亡监控、`ModelIdentity` 防串模型 | §3.3.1 / §4.4 / §6.4 | 仅作未来「模型隔离部署」参考；本期模型在同进程内加载 |
| MCP / Add-on / 认证 | MCP 双角色（客户端 + stdio 服务端）、Add-on 进程契约（`--localai-addon-v1`、loopback、per-start 凭证）、认证 / PII / 无痕 | §3.3.3 / §3.3.4 / §4.9 / §4.10 | 未来接工具 / 插件与 Web 鉴权时参考 |

**不借鉴**：Go / Echo 技术栈；80+ 后端与 OCI 镜像安装体系；Studio / Add-ons / Plugins 巨型功能面；P2P / Remotes / Federation；分布式调度（PostgreSQL / NATS / yamux tunnel / SmartRouter）；cloud-proxy / MITM；多租户认证体系（本工程本地单机）。详见 LocalAI 调研 §6 第 7 条。

### sherpa-onnx

- 模型契约（与现有实现一致）：ASR `T=61`、`decode_chunk_len=48`、`context_size=2`、`vocab_size=5000`；KWS chunk-8 `T=29`、前进 16 帧、4 个输出帧、38 个状态；metadata 动态维填 1。
- 端点检测口径：`OnlineRecognizerResult::is_final` 仅由 `online-websocket-server-impl.cc` 在 `IsEndpoint()` 时置位；`"is_final"` 仅流式 Paraformer 使用；zipformer transducer 靠 `num_trailing_blanks` + `EndpointConfig`（默认 rule2：尾静音 1.2 s 且本段有非静音）判端点。是理解「is_final 不是模型输出」的依据，也是 VAD 之外的轻量判端备选。
- **在线降噪**：`OnlineSpeechDenoiser` C API（`SherpaOnnxCreateOnlineSpeechDenoiser` / `Run` / `Flush` / `Reset`，`sherpa-onnx/c-api/docs/speech-enhancement.dox`）支持 GTCRN（`gtcrn_simple.onnx`）与 DPDFNet（16 kHz 系列，带 `attenuation_limit_db`）；实现参考 `online-speech-denoiser-gtcrn-impl.h`、`online-speech-denoiser-dpdfnet-impl.h`、`online-speech-denoiser-stft-impl.h`。
- **VAD**：`SherpaOnnxCreateVoiceActivityDetector` C API 支持 Silero VAD / TEN VAD / FireRed VAD（`c-api/docs/vad.dox`），作 VAD 候选实现参考。
- **声纹**：`SherpaOnnxCreateSpeakerEmbeddingExtractor` / `SpeakerEmbeddingManager`（`c-api/docs/speaker-embedding.dox`）支持 `3dspeaker_speech_eres2net_base_sv_zh-cn_3dspeaker_16k.onnx`、`3dspeaker_speech_campplus_sv_zh-cn_16k-common.onnx`、`wespeaker_zh_cnceleb_resnet34.onnx` 等 ONNX 模型，是声纹本地化的实现参考。
- 离线 TTS：`sherpa-onnx/csrc/offline-tts*.cc` 与 `c-api/c-api.h` 的 OfflineTts 接口，是阶段 3 接入本地 TTS 的 API 参考。
- C API 的 `SherpaOnnxOnlineStreamSetOption/GetOption`、`SherpaOnnxOnlineStreamIsEndpoint` 等命名可作接口设计参照。

### robot_api_gateway

- **ROS 1 节点内嵌 HTTP 网关写法**：`main.cpp` 只做参数与装配（launch / config 参数、`AsyncSpinner` 驱动回调）；`state_cache.h` 由 ROS 回调线程写缓存、HTTP 线程只读快照；`http_bridge.h/.cpp` 路由只做协议转换与业务分发，耗时任务丢 worker 线程；响应时才做数据新鲜度降级。
- **协议 / 配置分层**：协议编解码独立静态库（`gateway_protocol`），端口 / TLS / 超时等现场项走 `config/api.yaml` + launch，话题 / 服务名写死在 `main`。
- **限制**：它是请求-响应轮询（`/req/` 轮询），没有 SSE / 长连接；依赖的 `robot_http` 库不在本仓库。我们借它的分层思路，HTTP 实现 vendor 单头 `cpp-httplib`（加 `nlohmann/json`）；可选 ROS 桥接节点照它的结构写。

### x2 的 AEC / 降噪实现摘要（NS 选型依据）

x2 从 `/aima/hal/audio/capture` 拿 4 mic + 2 ref 交织流（16 kHz S16LE），`AudioProcessor.feed_and_extract` 解交织成 100 ms 帧，每帧选 RMS 最强 mic、ref 取 2 路均值：

| 模式 | AEC | 降噪 NS | 关键参数与实测 |
|---|---|---|---|
| `raw_lvqe`（默认） | LocalVQE v1.4-AEC（`lvqe_aec.py` + `liblocalvqe.so` + `localvqe_v14aec.gguf`） | DFSMN ANS 48k（`dfsmn_ns.py` + `dfsmn_ans48k.onnx`） | LocalVQE：16k 单通道、hop 256 样本（16 ms）、单线程、echo-only（不降噪）、RTF 0.32。DFSMN：ModelScope `iic/speech_dfsmn_ans_psm_48k_causal`（Apache-2.0），6.05 MB ONNX；9 层 UniDeepFsmn lorder=20 → 感受野 172 帧（3.44 s）；16k→48k soxr → 48 kHz fbank（120 mel / 40 ms 窗 / 20 ms 移 / dither=1.0 / pre-emph 0.97）→ chunk 16 帧（320 ms）取 [172+新帧] 掩码 → STFT/OLA（1920/960 Hamming）→ 48k→16k；等长输出，预垫 `output_delay_samples=9770` 样本 @16k（≈0.61 s 上界），RTF ≈0.10（Orin，单线程） |
| `raw_dfn3`（回滚） | NLMS AEC（`doa/audio_cleanup.py`，512 抽头=32 ms，步长 0.3，ref 均值） | DFN3（`dfn3_denoiser.py` + `libdeep_filter_ladspa.so`，Rust LADSPA） | DFN3 需 48 kHz（16k↔48k 线性插值 3×/抽取），30 ms 块（1440 样本），预垫 2 块（60 ms）；`atten_limit_db=12`（100 dB 会把唤醒词一起压掉，实测唤醒 0/3；12 dB 时 3/3 且底噪干净）；live RTF≈0.17，算法延迟约 40 ms；纯噪声段 rms 150→3（约 -34 dB）；资产许可 **PENDING**、48 MB aarch64 二进制 |
| `proc` | 思必驰节点（AEC + 波束 + outgain4） | 同左 | `/agent/process_audio_output` + 主控板 VAD 状态 |

其它：

- 参考通道回声门：非播放时 `ref_rms ≥ RAW_AUDIO_REF_GATE_RMS=0.003` 直接把帧置零并清预缓冲；播放期不置零供打断使用。
- 增益：`apply_asr_gain` 对数压缩（默认 50，基线 40）；**VAD 永远看增益前的降噪后音频**，避免底噪被放大成持续语音；**声纹也只看增益前的线性音频**。
- `adaptive_audio.py`（噪声地板分位数 + expander + AGC + tanh 限幅）存在于仓库、`run.sh` 也导出了 `INTERACTION_ADAPTIVE_*`，但 `interaction_agent.py` 未导入调用，不在主链路里；旧谱减法 `MultiChannelDenoiser` 已退役。
- 许可状态（`robot/assets.lock.json` / `THIRD_PARTY_NOTICES-cn.md`）：LocalVQE Apache-2.0 + ggml MIT；DFSMN Apache-2.0；DFN3 PENDING；Silero VAD MIT。

### 与 x2 的差异一览

| 环节 | x2 参考实现 | 本工程（zl_audio_interaction_robot） |
|---|---|---|
| 采集 | ROS 2 多通道音频话题（4 mic + 2 ref）+ LocalVQE AEC + DFSMN 降噪 | 海康拾音器 G.722.1 16 kHz 单声道（现有 `hk_mic_client`）；**无 AEC（无 ref）**，新增本地降噪 NS（候选见「降噪 NS 选型」） |
| 唤醒 | sherpa-onnx KeywordSpotter + 唤醒后分离 / 复检 / 声纹锁定 | 现有 `KwsDecoder` + `KwsContextGraph`（trie 束搜索）；唤醒音频直接提声纹绑定用户（无分离复检 / 拼音选路） |
| 声纹 | PC 端 ERes2NetV2 HTTP 服务（8099），pkl 库 | 本地 ONNX 声纹模型（阶段 0 离线对比选型）+ SQLite 用户库；同一套绑定 / 门控 / speaker bank / stable reference / 打断核验逻辑 |
| 分离 | MossFormer / WeSep 目标说话人分离（8096/8097） | 不做（单通道无法分离）；声纹对整句混合音频直接提取 |
| 多轮 / 单轮 | 默认多轮（60 s 聆听窗口、thinking 补充合并、speaking 打断）；单轮可配（6+6 s 旁人接管） | 同（状态机对齐 x2）；`session.mode` 可切换单轮 / 多轮 |
| 打断 | AEC 后的语音打断（0.6 s + 声纹 0.35）+ 唤醒词打断；ROS 2 播放 | 语音打断（0.6 s + 声纹 0.35）+ 唤醒词打断；播放改浏览器 WAV，打断 = 服务端 `interrupt` 事件让浏览器停播 |
| 句尾 | Silero VAD 两级判端 | 同款 Silero VAD（ORT 本地加载，暂定；对比表见「VAD 选型」），参数沿用 |
| ASR | PC 端 SenseVoice 批量 HTTP `/asr` | 本地流式 zipformer2 `AsrDecoder`（480 ms，带标点） |
| LLM | OpenAI 兼容流式（PC 代理或直连） | 外部 Ollama `qwen3:4b`（同一 OpenAI 兼容协议，HTTP/Web 访问，项目内不部署） |
| TTS | PC 端 CosyVoice3 / Kokoro HTTP 服务 | sherpa-onnx 离线 TTS 本地合成 WAV |
| 播放 | ROS 2 `/aima/hal/audio/playback` | 浏览器 Web 播放（SSE `audio_ready` + `<audio>`，可回执 / 停播） |
| 记忆 | SQLite 对话历史 + 长期记忆（LLM 提取 + 证据校验 + embed 检索） | 同（SQLite，与声纹同库；embeddings 走外部 Ollama，不可用时降级） |
| 视觉 / 知识库 / 动作 | 视觉描述、KB 检索、Function Call 动作 | 本期不做（后续可选） |
| 对外 / 观测 | Dashboard HTTP 事件上报 + ROS 2 音频 | Web SSE 观测页 + 可选 ROS 1 指令话题；SSE 续传 / `resync` 与 `/healthz` `/readyz` `/metrics` 借鉴 LocalAI |

---

## 待定参数表

| 参数 | 当前值 / 候选 | 位置 |
|---|---|---|
| 降噪方案 | 候选：Online GTCRN（首选）/ Online DPDFNet / DFSMN ANS 48k（备选）；阶段 0 离线 A/B 后定稿 | 配置，模型放 `weight/ns/` |
| 降噪开关 / 衰减上限 | `ns.enable` 默认开；DPDFNet / DFN3 类带 `attenuation_limit_db`（待定，参考 12 dB） | 配置 |
| 声纹模型 | 候选：FunASR ERes2NetV2（对齐 x2）/ sherpa-onnx ERes2Net base / CAM++ / WeSpeaker；阶段 0 离线对比后定稿 | 配置，模型放 `weight/voiceprint/` |
| 声纹阈值（待现场标定） | 参考 x2：唤醒身份 0.30 / 回退 0.20（preset 0.50）；每句门控 0.2（preset 0.5）；speaker bank 0.50 / margin 0.10；打断 0.35 | 配置 |
| 声纹预处理 | 去直流 + 有界线性归一化（目标 RMS 0.03、增益上限 6、峰值上限 0.8）；只用 NS 后增益前音频 | 代码常量 + 配置 |
| 会话模式 | `session.mode = multi_turn`（默认，对齐 x2）/ `single_turn`（一句一唤醒） | 配置 |
| 聆听窗口 / 单句录音上限 | 多轮 60 s（每句回复后重新计满）/ 30 s；单轮 6 s + 6 s 旁人接管 / 12 s 硬限 | 配置 |
| 唤醒应答 | `wake_response.enable`（可选播放「我在，你说」WAV）；不开则跳过 `Acknowledging` | 配置 |
| 唤醒回填 / 预缓冲 | 回填 100 帧（1 s，含唤醒词，沿用现有 `KwsAsrSession`）；端点预缓冲 0.3 s | 配置 |
| 冷却 / 断流强制结束 | 回复后冷却 0.2 s（并 reset VAD 一次）；音频回调断流 > 1.2 s（可配 2.0 s）强制句尾 `truncated=true` | 配置 |
| 打断参数 | 语音打断：0.6 s 核验、阈值 0.35、失败重试 0.8 s、开播后 1.2 s 内不响应；打断收音 0.8/0.9/2.0/6.0 s；打断候选最小 3 个有效词 | 配置（照 x2） |
| VAD 选型 / 阈值 | 暂定 Silero VAD v5.1；语音 0.07 / 静音 0.015 / 深静音 0.01 + 800 ms / 浅停顿 1200 ms；窗 512 样本（32 ms） | 配置，现场可调 |
| Ollama 地址 | `http://<host>:11434`（OpenAI 兼容 `/v1/chat/completions`，项目内不部署） | 配置，可改 |
| Ollama 模型 | 暂定 `qwen3:4b`（外部服务）；embeddings 模型可配（长期记忆检索） | 配置，可改 |
| system prompt | 待定（阶段 1 写一版中文简短助手提示词，对齐 x2 的简短口语 / 无 emoji 约束） | 配置 |
| 记忆 | SQLite `data/zl_audio_interaction_robot/assistant.db`；prompt 最近 5 轮 / 保留 10 轮；长期记忆每 3 句或 20 s 提取一批；检索 top_k 3 | 配置 |
| TTS 模型 | sherpa-onnx 中文离线模型（候选：vits-melo-tts-zh_en、kokoro 多语、matcha 等），阶段 3 定 | `weight/` |
| HTTP 端口 | 默认 8088 | 配置 |
| 唤醒方式 | 默认 KWS 唤醒（现有唤醒词文件 `audio_ai_process/keywords/kws_keywords.txt`） | 配置 |
| 输出目录 / DB | `results/zl_audio_interaction_robot/` / `data/zl_audio_interaction_robot/assistant.db` | 配置 |
| SSE 长连接 | 事件 ring 缓冲 2048 事件 / 4 MiB、回合结束保留 30 s、重启续传用 `Last-Event-ID` / `?after=`、并发流上限 8、心跳间隔待定（借鉴 LocalAI） | 配置 |
| 观测端点 | `/healthz`、`/readyz`、`/metrics` 默认开 | 配置 |
| 模型前后处理 / 测试归属 | NS / VAD / 声纹 / TTS 的推理封装、前后处理与模型级 A/B 自检放 `audio_ai_process/`（模型权重仍在 `weight/`）；新工程只做编排 | 工程约定 |
| 平台 / ORT | x86_64 → ORT 1.23.2；aarch64 → ORT 1.18.0 | 现有 CMake 口径 |

---

## 已知限制

| 位置 | 问题 | 影响 |
|---|---|---|
| 全工程 | 当前处于设计阶段，`zl_audio_interaction_robot/` 尚未实现 | 所有章节为设计稿，命令 / 接口细节随实现微调 |
| 音频输入 | 海康单通道无 ref 无多麦：不做 AEC、不做目标说话人分离 | 浏览器播放若与拾音器同处会回采（打断阈值与回声余量需现场调）；旁人同时说话会拉低声纹相似度导致拒绝 |
| 唤醒 | 无 x2 的分离复检与拼音选路，仅靠 KWS 本身 | 嘈杂 / 运动环境下漏唤醒或误唤醒率高于 x2 |
| 降噪 / 声纹 / TTS 模型 | NS、声纹模型待阶段 0 离线对比定稿；TTS 模型阶段 3 定；阈值需现场标定 | 定稿前集成行为与指标为预期值 |
| 声纹阈值 | 不同 embedding 模型的阈值不可复用（如 CAM++ 与 ERes2NetV2 均为 192 维也不兼容） | 换声纹模型必须重新标定并备份 / 重建用户声纹库 |
| LLM | 依赖外部 Ollama 服务 | 离线时不可用；失败 / 超时按状态机回落，无本地兜底模型 |
| 平台 | x86_64（ORT 1.23.2）与 aarch64（ORT 1.18.0）ORT 版本不同 | 模型与依赖需双平台分别验证 |
