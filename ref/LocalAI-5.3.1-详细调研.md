# LocalAI 5.3.1 详细调研

> 参考项目：`ref/LocalAI-5.3.1`（Go 1.26，模块 `github.com/mudler/LocalAI`，MIT 许可）。
> 本文重点：**功能全景、各类协议/接口、核心通讯链路**（HTTP 入口 → 中间件 → 模型解析 → gRPC 后端进程 → 响应/流式；分布式模式的 PostgreSQL/NATS/WebSocket tunnel/P2P；MCP / Add-on / Studio / 分布式调度等）。
> 文中路径均相对 `ref/LocalAI-5.3.1/`。

---

## 0. 一句话概览与核心结论

LocalAI 是一个 **Go 编写的单体式 AI 网关/平台**：

- **对外**：一套 HTTP API 同时说多种协议——OpenAI 兼容（Chat/Completions/Embeddings/Audio/Images/Models/Realtime）、OpenAI Open Responses（HTTP + WebSocket）、Anthropic Messages、Ollama、ElevenLabs（TTS/音效）、Jina（rerank）、LocalAI 原生 REST（TTS/VAD/模型管理/集群/Studio/MCP 辅助接口）、MCP（客户端 + stdio 服务端）、Chats SSE / WebSocket / WebRTC。
- **对内**：**每个模型一个独立 gRPC 后端进程**（`backend/backend.proto`，C++/Go/Python/Rust 多种实现，通过 OCI 镜像按需安装），HTTP 处理器经 `core/backend` → `pkg/grpc` 客户端调用该进程。模型配置（YAML）决定 backend、参数、模板、路由/故障转移/MCP 等。
- **分布式**：frontend 无状态，状态/节点注册/任务存在 **PostgreSQL**，广播用 PostgreSQL `LISTEN/NOTIFY`（`pgbus`）+ 可选 **NATS**；worker 不直连 PostgreSQL，通过 **NATS / WebSocket yamux tunnel / P2P(libp2p)** 附着，由 **SmartRouter** 做放置、加载、驱逐与调度。
- **扩展形态**：**Add-on**（宿主管理的独立进程，`--localai-addon-v1`，loopback 端口 + 每次启动凭证）提供工具/UI/连接器；**Studio** 提供 Chats/Agents/Projects/Files/Skills/Sandbox 等；**Collections** 是内置 RAG 知识库；**MCP** 双角色（作为客户端连外部 MCP 服务器、作为 stdio/in-process MCP 服务器对外暴露管理工具）。
- **对语音交互直接相关**：OpenAI Realtime API（WebSocket + WebRTC 两种传输，模型 `pipeline:` 配置 VAD→转写→LLM→TTS，支持流式开关与分句/TTS 流式）、`/v1/audio/*` 与 `/tts` `/vad`、语音档案（voice-profiles）、声纹识别（voice verify/embed/identify/register/forget）等。

---

## 1. 仓库结构与模块地图

```
cmd/
  local-ai/                主程序入口（kong CLI 解析；env 文件加载；removedoptions 检查）
  localai-relay/           P2P 中继独立程序
core/
  application/             组合根 Application：持有 ModelLoader、ConfigLoader、GalleryService、
                           AuthDB、路由器/PII/准入/故障转移、分布式服务、Studio、Collections、Add-ons 等，
                           New() 按序装配全部服务（startup.go），Shutdown 统一收尾
  backend/                 核心调用层（llm/messages/embeddings/transcript/tts/image/video/rerank/score/vad/
                           face_*/voice_*/token_classify/...），把请求翻译为 proto 并调 gRPC 客户端
  cli/                     CLI 命令：run / worker / agent-worker / mcp-server / models / backends /
                           cluster / p2p / chat / tts / transcript / benchmark / addons / library / plugins 等
  config/                  ApplicationConfig、ModelConfig（YAML）、运行时设置、集群设置
  gallery/                 模型画廊与后端目录（backend/index.yaml 的源），importers / remotemodel
  http/                    Echo 服务器：app.go（中间件与错误处理）、routes/（所有路由注册）、
                           endpoints/（openai/openresponses/anthropic/ollama/elevenlabs/jina/localai/mcp/
                           studio/p2p/cluster/... 的实现）、middleware/（认证/路由/PII/准入/追踪/用量等）、
                           auth/（账号、RBAC、API Key、OIDC/GitHub）、sse/（SSE 写出）、react-ui/（React SPA）、
                           tlsconf/、static/
  schema/                  HTTP 协议 DTO（OpenAIResponse、OpenAIRequest 等）
  services/                约 50+ 子服务：worker（分布式 worker 生命周期/supervisor/隧道/控制面）、nodes（节点注册/
                           SmartRouter/健康检查/模型加载调度）、cluster（前端集群/peer 身份/成员）、distributed、
                           carrier（NATS/tunnel 路由接缝）、messaging（广播总线）、routing（智能路由/PII/准入/
                           billing）、failover（故障转移链/探活/同步）、mcp（外部 MCP 客户端）、addons（网关/运行时/
                           策略/安装包）、studio（Chats/Agents/文件/触发器/技能等）、collections（知识库）、
                           galleryop（模型/后端安装操作）、upgraderun（更新编排）、reclaim（存储回收）、
                           monitoring（指标）、promptcachesvc（磁盘 prompt 缓存）、syncstate / advisorylock 等
  startup/                 启动辅助
  templates/               提示词模板求值
  trace/                   内部 API/后端 trace 存储（持久化）
  telemetry/               OTel/遥测上下文
  privacy/                 隐私/无痕存储策略（privacy.Allows）
  systemone/、library/、priority/、promptcache/
pkg/
  grpc/                    gRPC 客户端/服务端、backend 协议生成代码（proto/）、认证 token、连接缓存、WatchDog
  model/                   ModelLoader：模型加载/合并、后端进程启动（--addr 动态端口）、后端 LRU/驱逐、
                           external backend、backend 日志
  functions/               工具调用（OpenAI function calling）解析与 schema
  addons/                  Add-on SDK/契约/protocol/打包
  stores/...               本地/KV/向量存储
  mcptransport/            MCP 远程传输封装（Streamable HTTP / SSE）
backend/
  backend.proto            后端 gRPC 协议（所有后端统一实现）
  index.yaml               后端目录（由 gallery/backends/index.yaml 生成）
  cpp/ go/ python/ rust/   各语言后端实现与 Dockerfile
addons/ plugins/           Built-in add-ons、Claude Code 兼容插件市场
gallery/ configuration/    Galleries 与配置模板
swagger/                   Swagger 文档与生成资源
docs/ website/             Hugo 文档站（docs/content/...）
tests/ scripts/            端到端测试与构建/部署脚本
Dockerfile docker-compose*.yaml 容器与分布式部署
```

---

## 2. 功能总览

### 2.1 推理与模型能力（多模态全覆盖）

| 能力域 | 已实现 | 说明 / 入口 |
|---|---|---|
| 文本生成 | Chat / Completions / Edits / Moderations | OpenAI 兼容；支持 tools/function calling、结构化输出、reasoning/thinking 字段、chat compression |
| Embeddings / Rerank | `/v1/embeddings`、`/v1/rerank`（Jina 兼容）、`/embeddings` | 向量与重排；供 Collections / 路由分类器使用 |
| 视觉 / 多模态聊天 | Chat 消息内图片 | 由视觉模型后端处理 |
| 图像 | `/v1/images/generations`、`/v1/images/edits`、`/v1/images/inpainting`、`/v1/images/upscale` | diffusers / stablediffusion-ggml 等 |
| 语音识别 STT | `/v1/audio/transcriptions`、`/audio/transcriptions`、`/v1/audio/diarization`、`/v1/audio/classification`、`/audio/transformations`、`/audio/transform`、`GET /audio/transformations/stream`（SSE） | 批量/流式接口；后端 RPC 含 `AudioTranscription`、`AudioTranscriptionStream`、`AudioTranscriptionLive`（双向流式麦克风 ASR）、`Diarize`、`VAD` 等 |
| 语音合成 TTS | `/v1/audio/speech`、`/audio/speech`、`/tts`、`GET /v1/audio/voices`、ElevenLabs `/v1/text-to-speech/:voice-id`、`/v1/sound-generation`、`/api/voice-profiles*`（语音克隆档案） | 后端 RPC：`TTS`、`TTSStream`、`TTSLive`（持久化流式合成）、`SoundGeneration` |
| Realtime 语音对话 | `/v1/realtime`（WebSocket / WebRTC）、`/v1/realtime/sessions`、`/v1/realtime/transcription_session`、`/v1/realtime/calls` | 模型 YAML `pipeline:` 定义 VAD → transcription → llm → tts 四个组件；支持流式 LLM/TTS/转写、`clause_chunking`、工具调用、模型 failover chain；会话启动前并行 warm-up 四个模型 |
| 声纹/人脸 | `/v1/voice/*`（verify/analyze/embed/register/identify/forget）、`/v1/face/*` | 说话人/人脸注册与识别（voice-profile 与 voiceprint 是两套） |
| 视频 / 3D / 动作 | `/video`、`/3d/generations`、`/3d/animate`、`/3d/remesh`、`/api/motion/sessions*`（pose 流） | 视频/3D 生成与动作捕捉（motion 走 WebSocket Protobuf） |
| 检测 / 深度 / 时序 / 决策 | `/v1/detection`、`/v1/depth`、`/v1/forecast`、`/v1/decisions`、SystemOne API | 目标检测、深度估计、时间序列预测、结构化本地决策 |
| PII 分类 | `TokenClassify` RPC（token-classification NER 模型） | 供请求侧 PII 中间件使用 |
| 微调 / 量化 | Fine-tuning RPC、Quantization RPC、对应 REST 与 add-on engine | 后端实现 `StartFineTune/FineTuneProgress/...`、`StartQuantization/...` |

**后端（backend）**：>80 个，按语言分布在 `backend/{cpp,go,python,rust}`；每个后端发布为独立 OCI 镜像（硬件变体：CPU/CUDA12/13/ROCm/Intel SYCL/Vulkan/Metal/Jetson L4T 等），首次使用某模型时按需安装。后端目录源在 `gallery/backends/index.yaml`，生成 `backend/index.yaml`。典型：`llama-cpp`、`vllm`、`transformers`、`diffusers`、`whisper`、`faster-whisper`、`piper`、`kokoro`、`sherpa-onnx`、`silero-vad`、`parakeet-cpp`、`qwen3-tts-cpp`、`moss-transcribe-cpp`、`cloud-proxy`、`localai-proxy`、`local-store`/`valkey-store`/`qdrant-store` 等。

**模型管理**：模型画廊（`/models/available`、`/models/apply`、`/models/import`、`/models/import-uri`、`/api/models/search`、`/models/jobs`…）、模型配置 YAML（`models/` 目录或 `--models-config-file`）、artifacts（HuggingFace 快照）、更新（model/backend/addon updates + upgrade runs：预览/执行/取消/重试/回滚/释放旧版本）、模型别名（`/api/aliases`）、加载状态/取消（`/api/models/:id/load-status`、`/api/models/:id/load-cancel`）、reload、pinned/disabled、VRAM 估算与回收。

**模型路由与可靠性**：智能路由 `router:`（score / KNN / embedding 缓存 / rerank 分类器，把请求改写到一个候选模型，记录 decisions）、failover chains（健康探活、pin、切换事件）、准入控制（每模型 `limits.max_concurrent`）、磁盘 prompt 缓存与 slot cache（`/v1/slots/save|restore`、`SlotCache` RPC）。

### 2.2 对话、Agent 与知识库（Studio / Collections）

- **Chats API**（`/api/chats`）与 Web UI：创建 chat → 发消息（异步 turn，立即返回 `started:true`）→ `/api/chats/{id}/events` SSE 读流式事件（含事件 id、断线续传 `after` / `Last-Event-ID`、ring 缓冲 2048 事件 / 4 MiB、`resync` 事件）→ 读 transcript（`/messages`）→ 停止 / 改标题 / 设置 / 导出 / 搜索 / 文件 / undo / 多个事件流上限（每用户每 chat 8 条，超出 429）。
- **Agents**：保存的 agent，带工具（MCP 工具、add-on 工具、内置工具、技能）、沙箱 profile、网络出口设置、子 agent、目标（goals）、循环（loops）、watches、triggers/automations、后台 jobs、长期记忆（memory）、上下文压缩（compression）、长对话、incognito 无痕。
- **Files / Projects / Workspace**：文件上传、共享文件夹、workspace 事件流 `/api/workspace/events`、版本 undo、页面/首页部件（Pages & Home）。
- **知识库 Collections**（`/api/collections*`，功能开关 `--disable-collections`）：文档分块（`LOCALAI_COLLECTIONS_MAX_CHUNKING_SIZE`）→ 调本机 embeddings API（内置调用，不需 API key）→ 存向量；默认 `chromem` 内存/本地引擎（纯语义），`postgres` 引擎支持 BM25+向量混合检索；默认 embedding 模型 `granite-embedding-107m-multilingual`；按用户隔离与共享（viewer/editor 角色）；agent 通过工具 `list_collections` / `search_collection` 使用。
- **Plugins**：兼容 Claude Code 插件格式（skills / commands / sub-agents / MCP servers / hooks），从 marketplace（GitHub 稀疏克隆或 JSON URL）安装并 pin 到 commit，按内容 digest 存文件；含代码的插件需在沙箱运行并需管理员同意。
- **Sandbox add-on**：隔离运行模型生成的代码（profile / 网络出口策略）。

### 2.3 扩展与团队能力

- **MCP**：
  - LocalAI 作为 **MCP 客户端**：模型 YAML 的 `mcp.remote`（HTTP：Streamable HTTP，失败回退 legacy SSE）与 `mcp.stdio`（本地子进程）；静态 Bearer 或 OAuth2 `client_credentials`（自动刷新）；工具/提示/资源发现；服务端工具回路（模型请求工具 → LocalAI 执行 → 结果回填，`agent.max_iterations` 限制）；支持 OpenAI Chat、Anthropic Messages、Open Responses 三种入口；`metadata.mcp_servers` 可按请求选择服务器。
  - LocalAI 作为 **MCP 服务器**：进程内 `localaitools` 工具集通过 in-memory MCP 暴露给 LocalAI Assistant（管理端点 → MCP 工具同步）；独立 stdio MCP 服务器 `local-ai mcp-server --target <LocalAI HTTP URL> --api-key <key> [--read-only] [--files-dir]`，让 Claude Desktop/Cursor 等管理 LocalAI。
- **Add-ons**（`/api/addons...`、宿主托管独立进程）：管理员安装有签名的包（zip/库源）；宿主以 `--localai-addon-v1` 启动，给每个 add-on 一个 loopback 端口、per-start 凭证与独立数据目录；契约 `Runtime` 方法 `Read` / `Preview` / `Apply` / `Receipt` / `OpenOutput`；可贡献工具、App/页面/UI slot、连接器、提醒、提案确认、host operations；多前端时由单独 owner 持有状态，前端通过互钉 TLS 的 carrier 转发；支持 OCI 镜像签名校验（cosign/sigstore）、更新/回滚/备份恢复；**Paired clients** 可拿到仅含指定 feature 的 client key（`client_self/client_addons/client_inference/client_folders`），经 `/api/client/addons/{addon}/...` 调 add-on。
- **认证与多用户**：
  - 传统 API Key（`LOCALAI_API_KEY` / `--api-key` 可逗号分隔多个）；
  - Auth DB（SQLite 默认 `{DataPath}/database.db` 或 PostgreSQL `--auth-database-url`；OIDC / GitHub OAuth / 邮箱密码；角色、feature 默认值与按用户覆盖、模型白名单与配额、邀请链接、API Key 管理（HMAC secret）、view-as、last activity、API key 数量限制）；
  - 路由级权限：公开发现路由（`/.well-known/localai.json`、`/api/instructions*`、swagger GET）、匿名启动路由、需凭证路由、管理员路由（RequireAdmin）、WebSocket tickets、CSRF（开启 auth 时）；
  - `requireAuthOrTrustedBind`：无认证绑定公网地址时拒绝启动（除非显式 `--allow-insecure-public-bind`）。
- **P2P / Remotes / Federation**：
  - P2P（libp2p）：身份密钥在 data path；模式 `off/connect/share`（`share` 需认证）；邀请配对设备；relay 中继 / 打洞 / LAN mDNS 发现；支持 P2P Remotes、P2P workers（`worker --join <invite>`）、P2P 模型分片 worker（llama.cpp rpc / MLX distributed / vllm / ds4-distributed）。
  - Remotes：把另一个 LocalAI 服务器的模型当本机模型用（`/api/remotes*`，可 adopt）。
  - Federation：一组 remote 共享一个模型名，支持 least busy / round robin 路由与故障转移、drain（`/api/federation*`）。
- **Cloud proxy / MITM**：`cloud-proxy` 后端正向代理 OpenAI/Anthropic/OrcaRouter/任意兼容供应商（passthrough 走 gRPC `Forward` 原样转发；translate 模式走普通 Predict/PredictStream；PII 默认开启；支持上游 key/secret 文件、Anthropic prompt caching、images）；`localai-proxy` 代理到另一台 LocalAI；MITM 代理截获/改写上游请求（`core/services/cloudproxy/mitm`）。
- **观测与诊断**：见 4.11。
- **CLI**：`run`、`models`、`backends`、`chat`（终端 agent）、`tts`、`sound-generation`、`transcript`、`benchmark`、`addons`、`library`、`plugins`、`mcp-server`、`worker`（含 `llama-cpp-rpc` / `mlx-distributed` / `vllm` / `ds4-distributed` / `p2p-worker`）、`agent-worker`、`cluster`、`p2p`、`util`（含 `addons-carrier-keys`）、`completion`。

### 2.4 面向语音助手的可参考点（后面 4.6/4.9 会详述）

- Realtime API 的 `pipeline`（VAD → 转写 → LLM → TTS）与流式/分句/打断式事件协议、warm-up 与失败前置；
- 音频相关原生端点（`/v1/audio/*`、`/tts`、`/vad`、voice-profiles、voice verify/embed 等）以及后端 RPC 的双向流式 ASR/TTS 设计（`AudioTranscriptionLive`、`TTSLive`）；
- HTTP + SSE/WebSocket + 状态机/重放（Chats 的 event id 与 ring buffer）；
- MCP 客户端/服务端的双角色做法，可为我们后续接入外部工具提供参考。

---

## 3. 各种协议与接口清单

### 3.1 客户端协议族总表

| 协议族 | 主要端点位 | 传输/流式 | 实现入口 |
|---|---|---|---|
| **OpenAI 兼容** | `/v1/chat/completions`（+ `/chat/completions`）、`/v1/completions`、`/v1/edits`、`/v1/moderations`、`/v1/embeddings`、`/v1/audio/transcriptions`、`/v1/audio/diarization`、`/v1/audio/classification`、`/v1/audio/speech`、`/v1/audio/voices`、`/v1/images/generations`、`/v1/images/edits`、`/v1/images/inpainting`、`/v1/images/upscale`、`/v1/models`、`/v1/models/capabilities`、`/v1/realtime*`、`/v1/mcp/chat/completions`（MCP 工具增强聊天） | JSON；`stream:true` 时 SSE；Realtime 走 WebSocket/WebRTC | `core/http/routes/openai.go`、`endpoints/openai/*`、`endpoints/localai/{tts,mcp,...}` |
| **OpenAI Open Responses** | `POST /v1/responses`（SSE）、`GET /v1/responses`（WebSocket）、`GET /v1/responses/:id`、`POST /v1/responses/:id/cancel` | HTTP SSE / WebSocket；响应元数据可持久化（auth DB）/分布式复制 | `routes/openresponses.go`、`endpoints/openresponses/{responses,durable,store,websocket,stream_tool_calls,...}.go` |
| **Anthropic Messages** | `POST /v1/messages`、`/messages` | JSON + SSE（`event:` + JSON 块）；要求 `max_tokens>0`；`x-request-id` 透传 | `routes/anthropic.go`、`endpoints/anthropic/{messages,stream_blocks}.go` |
| **Ollama 兼容** | `POST /api/chat`、`/api/generate`、`/api/embed`、`/api/embeddings`、`GET/HEAD /api/tags`、`POST /api/show`、`GET /api/ps`、`GET/HEAD /api/version`；可选 `GET/HEAD /` 心跳 | JSON / NDJSON 流 | `routes/ollama.go`、`endpoints/ollama/*` |
| **ElevenLabs 兼容** | `POST /v1/text-to-speech/:voice-id`、`POST /v1/sound-generation` | 音频流/JSON | `routes/elevenlabs.go` |
| **Jina 兼容** | `POST /v1/rerank` | JSON | `routes/jina.go` |
| **LocalAI 原生** | `/tts`、`/vad`、`/v1/vad`、`/audio/transformations`、`/audio/transform`、`GET /audio/transformations/stream`、`/stores/{set,delete,get,find}`、`/video`、`/3d/*`、`/v1/detection`、`/v1/depth`、`/v1/forecast`、`/v1/face/*`、`/v1/voice/*`、`/api/voice-profiles*`、`/v1/tokenize`、`/v1/detokenize`、`/v1/slots/{save,restore}`、`/api/score`、`/api/motion/sessions*`、`/v1/mcp/*`、`/api/cors-proxy`、`/v1/backend/{monitor,shutdown,load}`、`/backend/{monitor,shutdown,load}`、`/api/traces*`、`/api/backend-traces*`、`/api/backend-logs*`、`/ws/backend-logs/:modelId` | JSON / SSE / WebSocket（backend logs、motion） | `routes/localai.go`、`endpoints/localai/*` |
| **模型/后端/更新管理** | `/models/{apply,delete/:name,available,galleries,jobs,import,import-uri,reload,edit/:name,toggle-state,pinned}`、`/api/aliases`、`/api/models/*`（search/updates/upgrade/hold/adopt/load-status/load-cancel…）、`/backends/*`（apply/delete/:name/available/known/galleries/upgrades/updates/library）、`/api/backends/*`、`/api/updates/runs*`、`/api/storage*`、`/api/library/sources*` | JSON；长任务异步 job + 状态查询 | `routes/localai.go`、`routes/ui_api.go`、`endpoints/localai/*` |
| **MCP** | 外部 MCP 服务器（模型配置 `mcp.remote/stdio`）；LocalAI 自身 `local-ai mcp-server`（stdio MCP）；进程内 in-memory MCP（LocalAI Assistant）；REST 辅助：`GET /v1/mcp/servers/:model`、`/v1/mcp/prompts/:model`、`POST /v1/mcp/prompts/:model/:prompt`、`GET /v1/mcp/resources/:model`、`POST /v1/mcp/resources/:model/read`、`POST /v1/mcp/chat/completions` 等 | stdio / Streamable HTTP / legacy SSE / in-memory | `core/services/mcp/remote.go`、`pkg/mcptransport/`、`core/services/localaitools/`、`core/cli/mcp_server.go`、`endpoints/mcp/*` |
| **Chats / Studio（REST + SSE）** | `/api/chats*`（CRUD、messages、`/events` SSE、stop、settings、files、export、search、undo、MCP 工具/资源、mcp-apps）、`/api/agents*`、`/api/projects*`、`/api/mcp-connectors*`、`/api/workspace/events`、`/api/operations*`、`/api/files*` 等 | JSON + SSE（`id: <run>.<n>`，可续传） | `routes/studio.go`、`endpoints/studio/*` |
| **管理 / 集群 / 节点 / P2P** | `/api/node/register`、`/api/node/:id/{heartbeat,drain,resume,deregister,models,split,staged-models}`；`/api/nodes/*`（admin：列表/历史/审批/drain/标签/限制/VRAM budget/模型卸载/backend logs…）；`/api/cluster/*`（含 `GET /api/cluster/connect` tunnel）；`/api/p2p/*`（status/invites/devices/relays/me/groups/split-workers/lan/redeem/routes/device/session）；`/api/remotes*`；`/api/federation*` | JSON / WebSocket | `routes/{nodes,cluster,p2p,localai}.go` |
| **认证 / 客户端** | `/api/auth/*`（登录、OAuth 回调、API key、用户管理、邀请、profile、limits…）；`/api/client/*`（pairing-codes、pair、keys、self、`/api/client/addons/{addon}/...`） | JSON；Cookie / Bearer / CSRF | `routes/{auth,client}.go`、`core/http/auth/*` |
| **发现 / 文档 / UI** | `GET /.well-known/localai.json`、`/api/instructions[/:name]`、`/api/features`、`/version`、`/system`、`/healthz`、`/readyz`、`/metrics`、`/swagger/*`、`/app/*`（React SPA） | JSON / HTML | `routes/{localai,features,health,ui,ui_api}.go`、`core/http/react-ui/` |

### 3.2 中间件与请求生命周期的公共约定

所有推理端点共享同一套“请求中间件”层（`docs/content/administration/middleware.md`）：

```
client ── auth ── model resolve ── route-model (智能路由) ── admission (并发限制) ── PII (NER) ── handler ── core/backend ── gRPC 后端 ── client
                         │                       │                         │
                         │                       └─ /api/router/decisions  └─ /api/pii/events
                         └─ ModelConfigLoader
```

- **模型解析中间件**（`middleware/request.go` 的 `RequestExtractor`）：按 usecase 过滤可用模型（`FLAG_CHAT` / `FLAG_COMPLETION` / `FLAG_EMBEDDINGS` / `FLAG_TRANSCRIPT` / `FLAG_TTS` / `FLAG_IMAGE` / `FLAG_UPSCALE` / `FLAG_DIARIZATION` / `FLAG_SOUND_CLASSIFICATION`），未指定 `model` 时取第一个可用或固定默认名（如 `gpt-4o`），解析 `ModelConfig` 放入 context（`CONTEXT_LOCALS_KEY_MODEL_CONFIG`、`CONTEXT_LOCALS_KEY_LOCALAI_REQUEST`）。
- **RouteModel**：若解析出的模型带 `router:` 配置，用分类器（score / KNN / embedding 缓存 / rerank）选择候选并改写 `input.Model` 与 `MODEL_CONFIG`，记录 `RouterDecisions`（`/api/router/decisions`）。
- **AdmissionControl**：按**被服务模型**的 `limits.max_concurrent` 做准入（在 RouteModel 之后，避免 router fanout 后下游过载）。
- **PII RequestMiddleware**：请求侧 NER 脱敏（适配器按协议区分：OpenAI/Anthropic/OpenResponses/Ollama/Completion），在模型解析后运行（按 served model 的 `pii` 配置）；`cloud-proxy` 默认开启；对 Realtime WebSocket/Responses WS 不适用（Responses WS 遇到开启 PII 的模型会以 `pii_unsupported_transport` 拒绝）。
- **其他公共中间件**：`UsageMiddleware`（用量统计 `StatsRecorder`）、`TraceMiddleware`（API trace）、`ExposeNodeHeader`（`X-LocalAI-Node`）、`ChatCompressor`（长对话压缩）、`Admission` 相关错误映射（503 + Retry-After、模型加载中重试等）。

### 3.3 内部协议

#### 3.3.1 gRPC 后端协议（`backend/backend.proto`）

一个 `service Backend`，所有语言后端实现同一套接口。主要 RPC 按类别：

- **模型生命周期/健康**：`Health`、`LoadModel(ModelOptions) (Result)`、`LoadProgress`、`Free`、`Status`、`ModelMetadata`。
- **文本生成**：`Predict(PredictOptions) → Reply`、`PredictStream(PredictOptions) → stream Reply`、`TokenizeString`、`Detokenize`。
- **嵌入/重排/评分**：`Embedding`、`Rerank`、`Score`、`TokenClassify`。
- **图像/视频/3D/动作**：`GenerateImage`、`UpscaleImage`、`GenerateVideo`、`Generate3D`、`Animate3D`、`MotionStream (bidi)`、`Detect`、`Depth`、`Forecast`。
- **音频**：`AudioTranscription`、`AudioTranscriptionStream`、`AudioTranscriptionLive (bidi：Config + Audio 帧 → 文本 delta / eou / final_result)`、`TTS`、`TTSStream`、`TTSLive (bidi：首帧配置、后续文本、半关闭提交结束)`、`SoundGeneration`、`SoundDetection`、`VAD`、`Diarize`、`AudioEncode`、`AudioDecode`、`AudioTransform`、`AudioTransformStream (bidi)`、`AudioToAudioStream (bidi S2S)`。
- **声纹/人脸**：`VoiceVerify`、`VoiceAnalyze`、`VoiceEmbed`、`FaceVerify`、`FaceAnalyze`。
- **存储/缓存/指标**：`StoresSet/Delete/Get/Find`、`GetMetrics`、`SlotCache`。
- **微调/量化**：`StartFineTune`、`FineTuneProgress`、`StopFineTune`、`ListCheckpoints`、`ExportModel`、`StartQuantization`、`QuantizationProgress`、`StopQuantization`。
- **云代理透传**：`Forward(stream ForwardRequest) → stream ForwardReply`（原始 HTTP 请求双向流式转发，保留供应商 wire 格式）。

协议要点：`PredictOptions`/`ModelOptions` 等包含 `ModelIdentity` 字段——后端校验请求的身份与已加载模型一致，防止分布式模式下端口复用导致的路由串模型（issue #10952）。客户端 `pkg/grpc/client.go`：最大消息 50 MB；可选 bearer token（`LOCALAI_GRPC_AUTH_TOKEN`，GPRC Unary/Stream 拦截器校验 `authorization: Bearer ...`）；连接缓存（`connCache`）、在途计数/忙判定、WatchDog 追踪；支持自定义 dialer（分布式 tunnel 下 gRPC 走 tunnel 流而非 TCP）。

#### 3.3.2 分布式内部协议（NATS / tunnel / P2P / peer link）

- **控制面动词**（`core/services/workerctl` 定义 wire 格式，前端/worker/各 carrier 共用）：worker 安装 backend、模型加载/卸载、删除文件、drain、staged models、backend logs、prompt cache 控制等；前端半部接口 `nodes.NodeCommandSender` / `FileStager`，worker 半部 `controlServer`。
- **数据面 gRPC**：每模型一个 gRPC 地址（worker 动态端口，范围可由 `LOCALAI_GRPC_BASE_PORT`/`LOCALAI_GRPC_MAX_PORT` 等约束）；前端经 NATS 路由直连或 tunnel dialer。
- **NATS 路由**：控制动词 request/reply（subject 规则）；MCP agent RPC subject `mcp.<node>.tools.execute` / `mcp.<node>.discovery`；广播/队列组。
- **WebSocket tunnel**：worker 主动外连前端 `GET /api/cluster/connect`；wire 协议在 `core/services/tunnel`（request frame 带 tag + target，必有 reply frame），基于 **yamux** 双 lane：inference lane（模型调用/控制/健康，默认窗口）与 bulk lane（文件传输，窗口 4 MiB/32 MiB）；同一 replica 持有 inference lane 的 claim。帧大小用 64 KiB（gorilla 默认 4 KiB 会慢 5 倍，有测试约束不得直接构造 `websocket.Upgrader{}`）。
- **P2P tunnel**：worker 用 worker invite（`local-ai worker --join`）加入时，两条 lane 走 libp2p 流（`p2pnet.ProtoTunnelInference` / `ProtoTunnelBulk`），首帧 `tunnel.Hello`（uvarint 长度 + ≤4 KiB JSON：node/lane/credential），之后同一 yamux 会话。
- **广播总线**：`core/services/carrier` 的 `Broadcaster`：floor = `pgbus`（PostgreSQL LISTEN/NOTIFY，必需）；primary = NATS（可选）。每条广播只发一条总线（NATS 连接时发 NATS，否则发 pgbus）；所有进程都听 floor；NATS 配置了但不可达时 `/readyz` 503（`unavailable`），恢复后回到 NATS；总线切换触发 `syncstate`/failover 重读。
- **前端↔前端 peer link**：`--peer-address`/`--peer-tls`，前端之间 request/reply（WebSocket），用于 chat start/replay、后台 job、跨 replica 的 Open Responses store 复制与 cancel 委派。
- **状态一致性模式**（`.agents/distributed-state.md`）：shared（`syncstate`）、single-runner（`advisorylock` 选主）、stateless、per-instance 四选一。

#### 3.3.3 Add-on 进程契约（`pkg/addons/contract`、`pkg/addons/sdk/protocol`）

- 宿主以 `--localai-addon-v1` 启动 add-on 可执行文件；协议 `protocol.Run` 读取启动数据（loopback 端口、per-start 凭证、数据目录），在本地端口服务工具调用。
- `contract.Runtime` 五个方法：`Read`（工具/查询）、`Preview`、`Apply`、`Receipt`、`OpenOutput`；`contract.Envelope` 携带 actor/请求等；读写按 proposals 确认。
- 前端 → owner 的请求转发走 pinned mutual TLS carrier（`--addons-role=frontend` / `--addons-owner-address` / `--addons-owner-listen` / `--addons-carrier-dir`，由 `local-ai util addons-carrier-keys` 生成密钥集）。
- 包签名/校验：cosign + sigstore-go（`--require-backend-integrity` 严格模式、撤销 `not_before`）。

#### 3.3.4 MCP 传输

- 外部 MCP client（`pkg/mcptransport/transport.go`）：优先 `mcp.StreamableClientTransport`（Streamable HTTP，兼容无 session id 的服务器）；首次 POST 返回 HTTP 400/404/405 时回退 `mcp.SSEClientTransport`（legacy SSE，要求 message endpoint 同源）；认证失败/重定向不触发回退；本地 stdio 用 `mcp.StdioTransport`（`--localai-addon-v1` 风格子进程管理见 `endpoints/mcp/stdio_stderr.go`）；认证支持静态 bearer 或 OAuth2 `client_credentials`（`client_secret_env`）。
- MCP server：`local-ai mcp-server` 用 `mcp.StdioTransport` 对外；LocalAI Assistant 用 `mcp.NewInMemoryTransports()` 在进程内建 server/client 会话对（`LocalAIAssistantHolder`），工具注册在 `core/services/localaitools/server.go`。

---

## 4. 核心通讯链路（逐条拆解）

### 4.1 进程启动与装配

1. **入口** `cmd/local-ai/main.go`：加载默认 env 文件（Linux/macOS 为当前目录 `/etc/localai.env`），检查已移除的 P2P 选项，用 kong 解析 `cli.CLI`（子命令 `run`/`worker`/`models`/`mcp-server`/…）。
2. **`run` 命令**（`core/cli/run.go`）：
   - 解析 flags（`--address` 默认 `:8080`、`--data-path`、`--models-path`、`--auth-*`、`--distributed`、`--nats-url`、`--peer-address`、`--p2p-mode`、`--tls-*`、`--threads`、`--api-key`、`--disable-*`、`--addons-*` 等；flags 均带 `LOCALAI_*` 环境变量）；
   - `application.New(opts...)`（`core/application/startup.go`）：合并运行时设置（env/CLI 优先于设置文件）、初始化系统状态（模型目录、DataPath、生成/上传目录）、初始化 auth DB（SQLite/PostgreSQL，HMAC secret、迁移）、构造 `Application`（`newApplication` + `start()` 装配 ModelLoader、ModelConfigLoader、gallery service、监控、routing/PII/admission、failover、分布式/服务、addons、studio、collections 等）；检查已中断的更新、清理残留 partial 文件；`AwaitCollections` 等；
   - `http.API(app)`（`core/http/app.go`）构建 Echo 实例、中间件与全部路由；
   - `httpServe` 监听 `--address`（可选 TLS：TLS 1.3 最低、自签或证书文件、systemd socket activation）；
   - 启动 chat worker / add-on host ops；注册 drain 与优雅退出；监听开始后异步启动 collections（需回调自身 embeddings API）与数据转换；
   - 无认证绑公网地址时 `requireAuthOrTrustedBind` 拒绝启动（除非 `--allow-insecure-public-bind`）；`/readyz` 反映连接与 drain 状态。

### 4.2 HTTP 入口、错误处理与中间件顺序（`core/http/app.go`）

- **Echo 设置**：`e := echo.New()`；自定义 `IPExtractor`（`--trusted-proxies` 决定是否信任 `X-Forwarded-For` 等）；`BodyLimit`（`GeneralUploadLimitMB`）；自定义 `HTTPErrorHandler`：
  - 模型加载中 `respondModelLoading`（返回加载信息/Retry-After）；
  - 错误分类映射：`applyModelLoadCooldown`（加载冷却）、`applyModelLoadsBlocked`、`applyModelSwapDisabled`、`applyBackendAdmission`（`BackendAdmissionError` → `rate_limit_error`）、`applyNoAvailableNodes`；
  - 404：HTML 请求回退 React SPA，JSON 返回错误；错误体 `schema.ErrorResponse`；`OpaqueErrors` 时不带响应体（保留状态码与 Retry-After）。
- **全局 Pre/Use 顺序**（影响所有权重）：
  1. `TrustedProxies`（Pre）
  2. `StripPathPrefix`（Pre，反向代理前缀）
  3. `ExternalBaseURL`（Pre，外部 base URL）
  4. `RemoveTrailingSlash`（Pre）
  5. Machine-Tag 响应头（如配置）
  6. `SecurityHeaders`（CSP、X-Content-Type-Options、X-Frame-Options、Referrer-Policy）
  7. `Compression`（gzip，在 trace 之前安装以让 trace 记录明文）
  8. `accessLog`（xlog）
  9. `OTelTracing`（OTLP trace；在 Recover 之前让 panic 仍结束 span）
  10. `Recover`
  11. 指标中间件（`LocalAIMetricsAPIMiddleware`，若启用）
  12. `auth.Middleware`（`auth.WithWebSocketTickets(...)`：Cookie/Bearer/API key、WebSocket ticket；无 auth DB 且无 legacy key 时退化为放行）
  13. `Incognito`（隐私/无痕策略）
  14. `auth.CSRFMiddleware`（启用 auth 时）
  15. 路由级 admin 中间件（`RequireAdmin`）
- **认证/权限模型**：`core/http/auth` 提供 `RouteFeatureRegistry`（功能默认、按用户覆盖）、`RequireAdmin`、`NoopMiddleware`、WebSocket tickets、CSRF；公开发现路由白名单；匿名 bootstrap 路由；client key 仅按 feature list 放行。
- **按端点的路由级中间件链**（以 chat 为例，`routes/openai.go`）：
  `ExposeNodeHeader → UsageMiddleware → TraceMiddleware → RequestExtractor.SetModelAndConfigWithDefault(...) → SetOpenAIRequest → RouteModel(...) → AdmissionControl(...) → PII.RequestMiddleware(...) → ChatEndpoint`。
  Anthropic、OpenResponses、Ollama 等按协议复用相同结构（PII 适配器不同、错误/上下文处理不同）。
- **SSE/流式公共实现**：`core/http/sse`：`WriteEvent(w, name, v)` 输出 `event: <name>\ndata: <json>\n\n`（pooled encoder），`Events/Stream` 带心跳注释并处理订阅通道关闭（客户端重连补读）。

### 4.3 模型配置、模型解析与路由

- **ModelConfig YAML**（`core/config`，文档 `docs/content/models/model-configuration.md`）：
  - 基本：`name`、`backend`、`description`、`load_timeout`（分布式）、`parameters.model`（本地文件或 `huggingface://`、`github://` 等引用）、`download_files`、`artifacts`（HuggingFace 快照锁定 revision）、`template`（chat/completion）、`context_size`、`threads`、`gpu`/内存选项、`parameters` 默认值（请求可覆盖）、`mcp`（remote/stdio）、`agent.max_iterations`、`pipeline`（realtime 的 vad/transcription/llm/tts）、`pii`、`router`、`failover`、`limits.max_concurrent` 等；
  - 位置：`models/` 目录 YAML、`--models-config-file` 单文件多模型、远程 URL 配置；
  - 加载：`ModelConfigLoader` 按需读取/缓存，按 usecase 过滤（chat/completion/embeddings/transcript/tts/image/upscale/diarization/sound_classification 等）。
- **RouteModel / 智能路由**（`core/services/routing/router`、`core/http/middleware/route_model.go`）：解析 `router:` 配置，选择分类器（`score.go`、`knn.go`、`rerank.go`、embedding 缓存 `embedding_cache.go`、decisions `decisions.go`），命中后改写 `input.Model` 与 `MODEL_CONFIG`，记录请求来源（`router.SourceChat/SourceAnthropic`）和决策日志；模型无 `router` 时透传。
- **Failover**（`core/services/failover`）：模型 failover 链（`prober.go` 探活、`manager.go`、`schedule.go`、`statesync.go` 多前端同步），支持 `/api/failover*` 查询/事件/pin，realtime pipeline 各阶段也可配 failover chain。
- **Admission**（`core/services/routing/admission`）：每模型并发限制、全局准入 limiter；`BackendAdmissionError` 变为 429/`rate_limit_error`。

### 4.4 模型加载与后端进程（`pkg/model` + `pkg/grpc` + `backend/`）

1. **ModelLoader 加载入口**：`ml.Load(opts...)`（`pkg/model/initializers.go`）先查已加载缓存、合并并发加载（`operation_locks.go`）、做内存适配检查、资源/驱逐管理（`model.go`、LRU watchdog `wd`）、`Load` 失败清理调用 `StopGRPC`。加载事件通过 `BackendLoadObserver`/load observer 发出。
2. **后端解析**：`backend` 名称 → `GetAllExternalBackends(loadOpts)` 找到可执行文件或外部 URI（`LOCALAI_EXTERNAL_GRPC_BACKENDS` 等）；缺失则报 `ErrBackendNotFound`（带安装提示）。
3. **本地后端进程启动**（`spawnGRPCModel`）：
   - 分配 `127.0.0.1:<freeport>`，`StartProcess(uri, modelID, serverAddress, envVars)`（`pkg/model/process.go`）：
     - 检查/设置可执行位；
     - `run.sh`（Windows 用 `run.ps1` 经 PowerShell）作为 launcher，参数追加 `--addr <serverAddress>`；
     - 为进程建立隔离的 state dir / 临时目录，注入模型级 env vars、节点级 env（`ml.nodeBackendEnv()`）、`LOCALAI_LLAMA_GPU_SELECTION`（混合 GPU 偏好）、Vulkan ICD 路径等；
     - 启动并登记到 WatchDog；另起 goroutine tail stdout/stderr，写入 xlog 与 `backendLogs`（供 `/api/backend-logs` 与 WebSocket 查看），并监听进程退出（崩溃日志、退出码、`stoppingProcs` 区分主动停止）。
   - gRPC 就绪探测：`client.GRPC(...).HealthCheck` 循环（`o.grpcAttempts` 次、间隔 `o.grpcAttemptsDelay` 秒）；
   - `LoadModel` RPC：携带 `ModelOptions`（模型路径、参数、线程、GPU、context、配置等），失败返回具体启动错误（`grpcStartupError` 读进程退出码/diagnostic）；分布式 worker 侧会轮询 `LoadProgress` 续期 deadline；
   - 加载成功后模型进入 ModelLoader 缓存/LRU，记录地址→模型映射（`wd.AddAddressModelMap`）。
4. **后端 gRPC 服务端**（`pkg/grpc/server.go`）：后端可执行程序内调用 `pkg/grpc` 的 `StartServer`/`RunServer` 在 `--addr` TCP 监听；注册 `pb.BackendServer`；`serverOpts()` 设最大收发 50 MB，若环境变量 `LOCALAI_GRPC_AUTH_TOKEN` 非空则启用 unary/stream 拦截器要求 `authorization: Bearer <token>`；`startParentDeathWatcher()` 监视父进程（LocalAI）退出后自杀。
5. **后端实现**：`backend/cpp`（llama-cpp 等，C++ gRPC 框架在 `backend/cpp/grpc`）、`backend/go`（whisper、piper、sherpa-onnx、silero-vad、local-store、cloud-proxy、localai-proxy、qwen3-tts-cpp、moss-* 等）、`backend/python`（transformers、vllm、diffusers、faster-whisper、kokoro、coqui、mlx、sglang、insightface、speaker-recognition 等）、`backend/rust`；各后端通过 `gallery/backends/index.yaml` 编目并由 OCI 镜像分发；`--backends-path`/backend gallery/安装/升级/删除由 `core/services/galleryop` 等管理。
6. **模型卸载/回收**：LRU/内存压力/显式 `/backend/shutdown`、`/api/backend/shutdown`、模型删除/升级/`UnloadModel`；`Free` RPC（后端可返回 UNIMPLEMENTED 兼容）；`reclaim` 服务清理存储。

### 4.5 推理请求链路（以 OpenAI Chat 为例）

```
Client POST /v1/chat/completions
  → Echo 全局中间件（安全头/gzip/access log/OTel/metrics/auth/incognito/CSRF）
  → 路由级中间件（node header/usage/trace/模型解析/RouteModel/Admission/PII/压缩）
  → ChatEndpoint（endpoints/openai/chat.go）
      → 解析 schema.OpenAIRequest；模板求值（core/templates）构造 prompt；历史/工具/结构化输出处理
      → core/backend（llm.go：ModelInference / Messages…）
          → ModelLoader.Load（确保后端进程已加载）
          → pkg/grpc.Client.GRPC(...).Predict / PredictStream（PredictOptions，含 ModelIdentity）
              → gRPC 后端进程 Backend.Predict/PredictStream
          ← Reply / stream Reply（tokens、cached tokens、timings、ChatDelta）
      → 响应组装：OpenAI 响应 JSON 或 SSE chunk（data: {...} + [DONE]；stream_options.include_usage 的 usage trailer）
      → Usage/Trace 记录、指标计数
  ← HTTP 响应（JSON / SSE / 音频流等）
```

要点：
- **`core/backend` 是协议翻译 + 后端调度层**：`core/backend/llm.go`（chat/completion 调用、模板/思考/工具/grammar）、`messages.go`（兼容消息结构）、`embeddings.go`、`transcript.go`、`transcript_live.go`、`tts.go`、`tts_live.go`、`image.go`、`video.go`、`motion.go`、`rerank.go`、`score.go`、`vad.go`、`diarization.go`、`voice_*.go`、`face_*.go`、`token_classify.go`、`*_live.go` 等。
- **Chat 流式（`endpoints/openai/chat_emit.go`）**：`streamWorkerResult` 传递累计 `TokenUsage`（prompt/completion/total/cached/token generation timing）；`stream_options.include_usage` 发送标准 usage chunk（`choices: []`）；工具调用/增量组装；`ChatDelta` 来自 C++ 后端 autoparser（`use_tokenizer_template` 时内容与工具调用分离）。
- **Chat 压缩（compression service）**：超长对话由服务侧调用同一模型做摘要（`NewInferenceSummarizer`），在进入后端前压缩消息（受请求/模型设置控制）。
- **音频/图像等端点**：各自 schema 解析后进入对应 `core/backend` 函数并调用对应 RPC（`AudioTranscription`/`AudioTranscriptionStream`/`AudioTranscriptionLive`、`TTS`/`TTSStream`/`TTSLive`、`GenerateImage`/`UpscaleImage`、`GenerateVideo`、`Rerank`、`VAD`、`Diarize`、`AudioTransform*` 等）。

### 4.6 流式、实时与长连接链路

1. **SSE（Server-Sent Events）**
   - `core/http/sse`：`WriteEvent` 输出 `event: <name>\ndata: <json>\n\n`（同步池化缓冲）；`Events/Stream` 从 channel 推送、带心跳（`every`）防止代理断连、订阅者落后时关通道由客户端重连。
   - OpenAI Chat/Completions：`data: {...}\n\n` 增量 chunk，结束 `data: [DONE]`；`stream_options.include_usage` 追加 usage chunk。
   - Anthropic Messages：带 `event:` 名的事件块（`content_block_delta` 等）。
   - Chats API：`GET /api/chats/{id}/events` SSE，事件附带 `id: <run>.<n>`；支持 `?after=<id>` 与 `Last-Event-ID` 续传（补发丢失事件，相邻 text/reasoning delta 可裁剪；服务端保留最近 2048 事件或 4 MiB，turn 结束后保留 30 s；无法补齐时发 `resync` 事件；每用户每 chat 最多 8 条并发流，超出返回 429；指标 `localai_chat_event_resyncs_total`）。
   - `/audio/transformations/stream` 走 SSE；`/api/workspace/events` 等也走 SSE。
2. **WebSocket**（gorilla/websocket）
   - `GET /v1/responses`（Open Responses WebSocket 模式；`response.create`；PII 开启模型拒绝为 `pii_unsupported_transport`）；
   - `GET /v1/realtime`（OpenAI Realtime 会话，`realtime_transport_ws.go`：JSON 事件文本帧，输入输出音频以 base64 放在事件中，`SendAudio` 对 WS 是 no-op）；
   - `/ws/backend-logs/:modelId`、`/ws/nodes/:id/backend-logs/:modelId`（日志流）；
   - 分布式：worker tunnel `/api/cluster/connect`（yamux over WebSocket）、前端 peer link。
3. **WebRTC**（pion/webrtc v4）
   - `GET /v1/realtime` 的 WebRTC 传输（`realtime_transport_webrtc.go`，SDP/ICE/SCTP 等；需要 `opus` 后端用于音频编解码）；`POST /v1/realtime/calls`、`/v1/realtime/sessions`、`/v1/realtime/transcription_session`（转录会话）。
   - 设计文档 `docs/design/realtime-state-machines.md` 描述了 WS/WebRTC 传输层、turn 生命周期、连接生命周期、压缩等状态机与不变量（含 `formal-verification/*.fizz`）。
4. **OpenAI Realtime 的 Pipeline 模型（`docs/content/api/openai-realtime.md`）**
   - 模型 YAML：`pipeline: {vad, transcription, llm, tts}`（组件可引用 failover chain）；
   - 可选 `pipeline.streaming: {llm, tts, transcription, clause_chunking}`：逐级流式（LLM transcript delta、TTS 音频 delta、用户转写 delta、按子句合成/TTS 持久化输入等）；CJK/多语言子句切分（不支持空白句界的中文/日文/泰文）；
   - 默认会话开始时并行 warm-up 四个组件，全部就绪才创建会话，任何加载失败返回 `model_load_error`；工具调用/推理剥离；TTS 流式失败不重放、取消停止会话；VAD/STT/LLM/TTS 事件走 OpenAI Realtime 事件格式。
5. **Chat/Agent 的异步 Turn**
   - `POST /api/chats/{id}/messages` 立即返回 `{started:true}`；turn 在后台（或分布式 chat worker）执行模型循环（工具/子 agent/沙箱）；`/events` SSE 读写；transcript `/messages?after=` 读历史；`POST /api/chats/...` 停止/撤销；事件丢失可 resync；分布式下非归属前端通过 peer link 把请求转给运行 turn 的 replica。

### 4.7 分布式模式通讯链路

**角色**：
- **Frontend**：无状态 LocalAI 实例（`--distributed`，需 PostgreSQL + auth）；接收客户端 API 请求；用 SmartRouter 把模型调用路由到 worker；所有前端共享状态通过 PostgreSQL，并通过广播总线同步；每个前端有 `--peer-address`（peer link 可达）。
- **Worker**（`local-ai worker`）：通用、后端无关的进程；向 frontend 注册（`POST /api/node/register`，注册 token / join token），周期心跳（`POST /api/node/:id/heartbeat`），报告硬件/路由/模型/健康；按 frontend 指令安装后端并在**动态端口**上启动每个模型的 gRPC 进程（`supervisor.go`，端口范围受 `LOCALAI_GRPC_MAX_PORT` 等约束，端口隔离/复用风险处理）；**不直连 PostgreSQL**，只通过 NATS 或隧道/HTTP 与 frontend 通信。
- **Chat worker**（`--chat-worker`，`--chat-worker-max-turns`）与 **Agent worker**（`local-ai agent-worker`）：分别承担无人值守对话轮次（peer link 请求/回复、事件回放）和 MCP 工具执行（NATS/tunnel 上的 `AgentControl`）。
- **共享存储/总线**：PostgreSQL（节点注册表、job store、认证、集群设置、Open Responses 持久化、syncstate 表）+ `pgbus`（`LISTEN/NOTIFY`，floor 广播总线，必需）+ NATS（可选 primary 广播 + worker NATS 路由）+ S3/Garage（可选共享文件/聊天文件）。

**Worker 附着与路由**（`docs/content/administration/distributed-mode.md`、`.agents/distributed-seams.md`）：
| 路由 | 是什么 | 条件 |
|---|---|---|
| NATS | 控制动词走 NATS request/reply；数据（gRPC）直连 worker 动态端口 | 集群有 NATS |
| WebSocket tunnel | worker 主动连前端 `GET /api/cluster/connect`；yamux 双 lane（inference / bulk）承载控制与 gRPC 流；worker 无需入站端口 | 不需要额外组件 |
| P2P tunnel | 同上，走 libp2p 流（需 invite，`local-ai worker --join`） | 无需开放端口、无注册 token |
- 后端的选择：前端为每个 worker 记录 routes（`nodes.RoutesOf`，缓存 1 s），调用按 sticky route → direct → tunnel 依次尝试，仅在**未启动错误**（`ErrNoRoute`、`tunnel.NotStarted`，即对端未收到）时切换，超时/断流/收到响应都不切换；`carrier_weights`（nats 100 / websocket 50 / p2p 25，集群设置）只作排序平局。
- 广播总线：NATS 连接时发 NATS，否则发 pgbus；每条消息只发一处；配置了 NATS 但不可达→`/readyz` 503 且降级到 pgbus；总线切换/重连触发 `syncstate`/failover 重读。
- Worker 控制动词 wire 格式在 `core/services/workerctl`；`backend.install` / LoadModel / 卸载 / 删除文件 / drain / staged-models / backend logs / prompt cache 等通过 `NodeCommandSender`/`FileStager`（前端）→ `controlServer`（worker）。

**SmartRouter 调度算法**（`docs/content/administration/distributed-mode.md`）：
1. 模型已加载在节点 → 直接用该节点（per-model gRPC 地址）；
2. 剔除磁盘空间不足的节点（disk headroom）；
3. 优先 VRAM 足够的节点；有模型大小估算且无节点够时，在“最少驱逐一个即能腾出”的节点驱逐空闲模型（受保护：有在途请求、`min_replicas`、pinned、failover target；纯 CPU 节点仍可选）；都放不下 → 503 + `Retry-After`；
4. 无大小估算（或估算为 advisory）→ 空闲节点（零模型）→ 负载最低节点 → 无容量时驱逐最近最少使用的空闲模型；全忙则带超时等待；
5. 平局用 carrier weight（只连受限公网 relay 的节点最后考虑）；
6. 发送 `backend.install` 控制请求给 worker（worker 安装后端 OCI 并启动新 gRPC 进程，动态端口）；
7. 前端对该模型专属端口调用 gRPC `LoadModel`，结果记录数据库；加载过程有阶段/期限、`LoadProgress` 续期、`MODEL_LOAD_WAIT`（请求等待冷加载）、`MODEL_LOAD_STALL`（停滞转节点）；模型身份校验（`ModelIdentity`）防路由串模型。
- 其他：drain（排空节点但保留模型直到其他节点替代加载完成）、S3/HTTP 文件 staging、`--distributed-shared-models`（共享模型目录跳过 staging）、模型配置跨前端同步（`--model-config-resync-interval`）、heartbeat 去重 checkpoint 与 stale node 阈值。

**状态一致性与控制面**：`syncstate`（共享 map 表 + 广播同步 + 周期 reconcile）、`advisorylock`（单实例 leader 任务）、`pgbus`/`messaging`/`carrier`（接缝库隔离：只有 carrier 导入 NATS/pgbus/yamux 库，有 import 约束测试）、`cluste`/`nodes`（成员、节点注册表、健康、负载、限制、标签、VRAM budget、权重、模型历史/日统计）。

### 4.8 P2P、Remotes、Federation 与 Cloud Proxy

- **P2P**（`core/services/p2pnet`、`core/application/p2pnet*.go`、`docs/content/administration/p2p.md`）：
  - 基于 libp2p（+ kad-dht、zeroconf/mDNS）；服务器身份密钥存 DataPath（`--p2p-identity` 可覆盖；`--data-path -` 时需显式指定）；`p2p_mode` = `off`（默认）/`connect`/`share`（`share` 需认证）；
  - 配对：一次性邀请链接（绑定 peer ID）；配对后的设备/远端/worker 才被接受；中继 relay（`local-ai p2p` / relay 可独立部署，支持 token/开放模式、配额、限速）；LAN mDNS 发现；NAT 打洞；
  - 作为通道：Paired devices 可达 API；Remotes over P2P（用另一台 LocalAI 的模型）；P2P workers（tunnel 跑在 libp2p 流上，见 4.7）；Model-split workers（llama.cpp rpc / MLX distributed 分片模型，`--join <invite>`）；Federation（一组 remote 共享模型名，least busy / round robin + failover、drain）。
- **Remotes**：把另一台 LocalAI 的模型作为本机模型（可 adopt 到本地配置），通过 HTTP 或 P2P 访问；`/api/remotes*`。
- **Cloud proxy**（`docs/content/administration/cloud-proxy.md`、`backend/go/cloud-proxy`、`core/services/cloudproxy`）：
  - `backend: cloud-proxy` 的模型配置 `proxy.remote` 指向上游 OpenAI/Anthropic/OrcaRouter/任意 OpenAI 兼容端点；凭据支持 API key 或 secret 文件；
  - **passthrough 模式**：直接走 gRPC `Forward`（双向流，原始 HTTP 请求/响应不翻译，兼容上游新字段/SSE）；
  - **translate 模式**：走普通 `Predict`/`PredictStream` 协议翻译；
  - PII 过滤对 cloud-proxy 默认开启（显式 `pii.enabled: false` 可关）；支持 Anthropic prompt caching、images、proxy.remote、与 intelligent router 组合；
  - `localai-proxy`：代理到另一台 LocalAI（完整 API 语义）；
  - **MITM 代理**：`core/services/cloudproxy/mitm` 可按 host 截获并改写上游请求（证书/CA 管理、host 冲突检查），配套文档 `mitm-proxy.md`。

### 4.9 MCP、Add-ons、Studio / Collections 链路

**MCP 客户端链路**：
1. 模型 YAML `mcp.remote` / `mcp.stdio` 配置服务器列表；请求 `metadata.mcp_servers` 可只启用部分服务器；
2. `core/services/mcp` + `pkg/mcptransport` 建立会话（Streamable HTTP → 回退 legacy SSE；或 stdio 子进程）；缓存工具发现（`toolcache.go`、`discoverycache.go`）；OAuth2 `client_credentials` token 自动刷新；
3. Chat/Anthropic/OpenResponses handler 将 MCP 工具合入工具 schema；模型返回工具调用 → `endpoints/mcp/executor.go` 的 `LocalToolExecutor`（in-process）或 `DistributedToolExecutor`（NATS/tunnel 发到 agent worker，wire 结构 `MCPToolRequest` / `MCPDiscoveryRequest` → `MCPToolResponse`）执行 → 结果回填模型，循环受 `agent.max_iterations` 限制；
4. MCP prompts/resources 通过 REST（`/v1/mcp/prompts/:model`、`/v1/mcp/resources/:model`）列出/展开/读取；MCP Apps（交互式 UI）在 React 中承载。
**MCP 服务端链路**：
- LocalAI 内置管理/客户端工具通过 `core/services/localaitools` 统一注册（每个管理端点都有对应 MCP 工具，并有路由映射一致性测试保障）；LocalAI Assistant 用 in-memory MCP 会话对（`LocalAIAssistantHolder`）把这些工具提供给 chat；
- 独立 stdio MCP server：`local-ai mcp-server --target <url> --api-key <admin-key>`（`core/cli/mcp_server.go`，`mcp.StdioTransport`）。

**Add-ons 链路**：
- 宿主 `core/services/addons/gateway` 管理 add-on 生命周期；启动可执行文件 `--localai-addon-v1`，经 `pkg/addons/sdk/protocol.Run` 建立回 loopback 端口会话（per-start 凭据、数据目录、启动参数）；
- 工具/操作经 `contract.Runtime`（Read/Preview/Apply/Receipt/OpenOutput）执行；变更需用户确认（proposals/confirmation，聊天页面确认卡片）；host operations 由宿主按权限策略授权；连接器可在对话中产出提案/记忆笔记/上下文文件；
- 前端/owner 分离模式：`--addons-role=frontend` 的实例把 add-on 请求经 pinned mTLS carrier 转发给 owner（`--addons-owner-address`）；`local-ai util addons-carrier-keys` 生成证书；
- 包/库：OCI 或 zip 安装，库源可签名（cosign/sigstore）；升级/回滚/备份恢复由 addon 生命周期管理；UI 资源由 React 宿主加载（受信任代码）。

**Studio / Chats / Collections**：
- Chats：`POST /api/chats` 建会话 → `POST /api/chats/{id}/messages` 发消息（异步 turn）→ SSE `/events`（续传/重放，见 4.6）→ `/messages` transcript / 文件 / 目标 / 循环 / 触发器等；工具（内置工具、MCP 工具、add-on 工具、skills）、子 agent、沙箱（sandbox add-on）、长期记忆、上下文压缩、incognito；
- Collections：分块 → 进程内调用本机 embeddings API（不经过网络认证）→ 向量引擎（默认 `chromem`，或 PostgreSQL 引擎 BM25+向量混合）→ 搜索/分享/权限；Knowledge 页面与 agent 工具使用；
- 分布式下 chat turn 可由 chat worker 执行：前端 pick worker，经 peer link 请求/回复（`carrier.NewPeerReplies`），事件流可从任一前端经 owner 转发重放（2 s 超时 → resync）。

### 4.10 认证、隐私与安全链路

- **入口认证**（`core/http/auth` + `routes/auth.go` + `core/application/startup_auth.go`）：
  - Legacy API key：`LOCALAI_API_KEY`/`--api-key`（`X-API-Key` 或 Bearer）；
  - Auth DB：`--auth-enabled` + `--auth-database-url`（SQLite 默认 `{DataPath}/database.db`，或 PostgreSQL）；支持本地账号/邮箱密码、GitHub OAuth、OIDC；密码恢复命令；角色（admin/user 等）、功能默认与用户覆盖（`RouteFeatureRegistry`）、模型白名单、配额、邀请链接、API Key（HMAC secret 持久化/自动生成）、view-as、last activity；
  - 路由分三类：公开发现（well-known、instructions、swagger GET）、匿名启动、需凭证；admin 路由挂 `RequireAdmin`；`/api/features` 反映运行时开关（mcp/chats/collections/p2p/backend_install 等）；
  - Client keys（Paired clients）：配对码一次性换取 client key（kind=client，受 feature 列表约束，仅允许指定模型/指定 add-on/文件夹读写）；路由 `/api/client/*`；
  - CSRF 中间件（浏览器会话）、WebSocket tickets（WebSocket/WebRTC 认证）、`requireAuthOrTrustedBind` 保护公网裸奔。
- **隐私/无痕**（`core/privacy`、`middleware/incognito.go`）：按请求的 incognito 等级决定哪些存储允许（`privacy.Allows`）；`tests/e2e/incognito_test.go` 扫描所有存储防哨兵泄漏；trace 中 body 默认折叠/不记录 headers；`OpaqueErrors`；Chats 无痕模式。
- **PII**：NER 模型（如 privacy-filter）在请求侧脱敏（cloud-proxy 默认开启，按模型 `pii` 配置；适配各协议与 Ollama/MITM）；事件日志 `/api/pii/events`；旧 regex 模式已移除（启动警告）。

### 4.11 观测与诊断链路

- **OTel Tracing**：全局 `OTelTracing` 中间件（`OTEL_TRACES_EXPORTER` 要求 OTLP 时生效）→ 每请求 span；`TraceMiddleware` 记录内部 API trace 至 `core/trace`（内存+持久化，按 `tracing_max_items` 有界，支持 `/api/traces`、`/api/traces/summary`、`/api/traces/:id`、`/api/traces/clear`、`/api/backend-traces*`；`/app/traces/:id` 查看时间线与请求/响应体）。
- **Metrics**：Prometheus `/metrics`（管理权限）；`monitoring.LocalAIMetricsService`、请求指标中间件；chats resync 指标等。
- **日志**：`xlog` 结构化日志 + access log；后端进程 stdout/stderr tail → `backend_logs`（`GET /api/backend-logs`、`/api/backend-logs/:modelId`、`POST .../clear`、`WS /ws/backend-logs/:modelId`；节点侧 `/api/nodes/:id/backend-logs*` 与 WS）；`--log-level`、`LOCALAI_LOG_*`。
- **健康/发现**：`/healthz`、`/readyz`（认证/数据、drain、NATS 可达、peer address、collections 就绪、worker 就绪）；`/version`、`/system`、`/api/features`、`/.well-known/localai.json`、`/api/instructions[/:name]`（LLM 可读 Markdown/OpenAPI 片段）、`/api/models/capabilities`；`/api/models/config-metadata` 等。
- **诊断工具**：`--pprof`/`--pprof-address`（默认 127.0.0.1:6060）、`--request-phase-timing`；`local-ai benchmark`；`/api/operations` 操作历史/取消/重试（安装、更新等）；GPU/节点历史与日统计（`/api/nodes/history*`）。

---

## 5. 关键代码位置索引

| 主题 | 路径 |
|---|---|
| CLI 入口 / 子命令定义 | `cmd/local-ai/main.go`、`core/cli/cli.go`、`core/cli/run.go` |
| HTTP 应用与中间件顺序 | `core/http/app.go` |
| 路由注册 | `core/http/routes/*.go`（openai/anthropic/openresponses/ollama/elevenlabs/jina/localai/studio/auth/client/nodes/cluster/p2p/health/features/ui_api/...） |
| HTTP 协议端点实现 | `core/http/endpoints/{openai,openresponses,anthropic,ollama,elevenlabs,jina,localai,mcp,studio,p2p,cluster,client,notifications,plugins,addons}` |
| 中间件（路由/PII/准入/追踪/用量/压缩/无痕/安全） | `core/http/middleware/*.go` |
| SSE 工具 | `core/http/sse/{event,sse}.go` |
| 认证/账号/API Key/OAuth | `core/http/auth/`、`core/http/routes/{auth,auth_email,client}.go` |
| 应用装配（组合根） | `core/application/startup.go`、`core/application/application.go` |
| 模型调用与协议翻译 | `core/backend/*.go` |
| 后端 gRPC 协议与客户端/服务端 | `backend/backend.proto`、`pkg/grpc/{client.go,server.go,interface.go,conncache.go,proto/}` |
| 模型加载/后端进程启动/LRU 驱逐 | `pkg/model/{initializers.go,loader.go,process.go,process_launcher_*}` |
| 后端实现与构建 | `backend/{cpp,go,python,rust}/`、`backend/Dockerfile.*`、`gallery/backends/index.yaml`、`backend/index.yaml` |
| 模型配置/模板 | `core/config/`、`core/templates/`、`docs/content/models/model-configuration.md` |
| 智能路由/PII/准入/计费 | `core/services/routing/{router,pii,admission,billing}/` |
| Failover | `core/services/failover/` |
| 分布式：节点/调度/加载/健康 | `core/services/nodes/`、`core/services/cluster/`、`core/application/distributed.go` |
| Worker 生命周期/隧道/控制面 | `core/services/worker/`、`core/services/workerctl/`、`core/services/tunnel/` |
| 路由接缝与广播总线 | `core/services/carrier/`、`core/services/messaging/`、`core/services/pgbus/` |
| P2P/远端/联邦 | `core/services/p2pnet/`、`core/application/p2pnet*.go`、`routes/p2p.go`、`routes/localai.go`（remotes/federation） |
| Cloud proxy / MITM | `backend/go/cloud-proxy/`、`backend/go/localai-proxy/`、`core/services/cloudproxy/` |
| MCP 客户端/服务端/工具 | `core/services/mcp/`、`pkg/mcptransport/`、`core/services/localaitools/`、`core/cli/mcp_server.go`、`core/http/endpoints/mcp/` |
| Add-ons | `pkg/addons/`、`core/services/addons/`、`core/application/addon_*.go`、`core/http/endpoints/{addons,localai}` |
| Studio/Chats/Collections | `core/services/studio/`、`core/services/collections/`、`core/http/endpoints/studio/`、`routes/studio.go`、`routes/ui_api.go` |
| Realtime（WS/WebRTC/Pipeline） | `core/http/endpoints/openai/realtime*.go`、`core/backend/*_live.go`、`docs/content/api/openai-realtime.md`、`docs/design/realtime-state-machines.md` |
| 追踪/指标/日志/诊断 | `core/trace/`、`core/services/monitoring/`、`core/telemetry/`、`core/http/endpoints/localai/{backend_logs,backend_monitor}.go`、`routes/ui_api.go` |
| 文档（功能/架构/协议） | `docs/content/concepts/architecture.md`、`docs/content/administration/*.md`、`docs/content/api/*.md`、`docs/content/models/*.md`、`docs/content/features/*` |

---

## 6. 对本项目的借鉴

1. **协议分层**：把“客户端协议适配（OpenAI/Anthropic/原生） → 统一请求中间件（模型解析/路由/准入/隐私/用量/追踪） → 统一 core 调用层 → 独立后端进程”拆得很清楚。我们的 `zl_audio_interaction_robot` 可以复用这种分层思想：HTTP 层（Web/OpenAI 兼容子集）与核心 `AssistantSession` 分开，事件总线/快照与协议输出解耦。
2. **Realtime 语音链路**：其 `pipeline`（VAD→STT→LLM→TTS）+ 流式开关（LLM/TTS/转写/分句）+ 启动前并行 warm-up + 按阶段 failover 的设计，与我们的 VAD/端点/ASR/VAD 打断/按句 TTS 高度同构，可作为我们状态机与事件命名的对照（但不要照搬其 Go 实现）。
3. **SSE/WS 长连接工程细节**：事件 id 续传、ring 缓冲上限（2048 事件 / 4 MiB）、`resync` 语义、心跳注释、客户端重连 `Last-Event-ID`、每用户并发流限制——可直接借鉴到我们的 Web SSE 观测/聊天流。
4. **独立后端进程的 gRPC 边界**：每个模型一个进程、`--addr` 动态端口、`LoadModel/LoadProgress/Free`、gRPC bearer token、父进程死亡监控、`ModelIdentity` 防串模型——对我们“本地 ASR/TTS 模型隔离部署（可选独立进程）”有参考价值。
5. **MCP 双角色与 add-on 进程模型**：MCP 客户端（Streamable HTTP→SSE 回退、stdio、OAuth2）与 stdio MCP 服务器 `local-ai mcp-server`；add-on 以 `--localai-addon-v1` 启动、独立凭证/端口、owner 转发——适合我们未来接工具或插件时参考。
6. **可观测性**：`/healthz`、`/readyz`、`/metrics`、trace 存储、backend 日志 WS、`/.well-known` + `/api/instructions`（给 agent 的机器可读 API 说明）都很实用。
7. **不照搬**：Go/Echo 技术栈、80+ 后端与 OCI 安装体系、Studio/Add-ons/Plugins 巨型功能面、P2P 网络、云代理与分布式调度——这些与我们的本地轻量语音助手目标无关，只借模式不借实现。
