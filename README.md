# astrbot_plugin_snippet_router
不破坏前缀缓存、不打架人设的轻量级意图路由：按每条消息自动切换最合适的模型与工具白名单，用句末临时分片注入人设风格，支持缓存寿命感知、多模态看图听音判意图与失败自动兜底。
<div align="center">
  <img src="logo.png" alt="模块化路由 Logo" width="128" />
  <h1>astrbot_plugin_snippet_router（模块化路由）</h1>
</div>

面向 **AstrBot `>=4.24.0`** 的模块化多代理意图路由插件（基于 **TypeSafe Jev** / **Google Gemini Decision 1**）—— 仅在当前回合动态切换模型、按黑白名单隔离工具集，并通过**句末临时分片（`.mark_as_temp()`）**注入子代理专属人设与指令，保持原生前缀缓存、会话历史与记忆归档全程一致。

## ✨ 核心特性与架构改进

- **模块化核心层（`router_core/`）**：将配置解析、熔断限流、缓存追踪、唤醒守卫、多模态收集、上下文构建、判定后端、工具过滤、临时分片注入与失败兜底拆分为独立低耦合模块，入口 `main.py` 仅负责薄生命周期钩子编排。
- **路由人设自动防重 + 可选全局替换**：
  - 默认（关闭「替换全局人设」）将命中路由的 `persona_id`（通过 `PersonaManager` 解析）与 `system_prompt` 包装为句末 `.mark_as_temp()` 临时分片注入 `req.extra_user_content_parts`，不修改 `req.system_prompt`、不破坏前缀缓存，也不污染对话历史。
  - 若「路由人设」与当前会话已激活的全局人设一致，自动跳过重复注入（仍正常追加独立「追加指令」）。
  - 开启 `replace_global_persona`（「替换全局人设」）时，仅精准替换 `req.system_prompt` 中的 `# Persona Instructions` 段落，完整保留记忆插件、技能插件等其他注入内容；若未能安全定位原段落，自动退回句末临时注入。
- **ToolSet 非原地隔离 + 黑白名单过滤**：工具过滤时构造全新的 `ToolSet` 实例并按 `(tool.name, handler_module_path)` 稳定排序，避免跨会话污染与工具顺序抖动导致前缀缓存失效。支持 **白名单模式**（默认）与 **黑名单模式**（一键排除少数工具，放行其余及后续新装工具），插件启动时自动读取已加载的函数工具与 MCP 工具供 WebUI 搜索多选，同时兼容填写插件名。
- **支持无文本纯媒体消息判定**：当用户发送纯图片、纯语音或引用消息中的媒体（`message_str` 为空）时，只要满足唤醒条件同样正常进入意图判定；`/` 指令拦截与群聊 `only_wake_in_group`（`@bot` / 引用 bot / 唤醒前缀）守卫完整保留。
- **缓存寿命感知与双判定后端**：支持 TypeSafe Jev（`/v1/systemone`）与 Google Gemini Decision 1（`/v1beta/decisions`），支持按 Provider 追踪 Prompt Cache 存活状态、回传近期路由轨迹与自定义路由策略，并支持 Gemini 多模态 400 自动退回纯文本重试。
- **并发安全的单轮作用域与兜底**：通过 `event.set_extra("selected_provider", ...)` 与事件级暂存态实现高并发无串扰的单轮切模型；首选 Provider 返回 `role == "err"` 时按 `fallback_provider_ids` 顺序重试，并在 `on_agent_done` 修正写入历史的错误回复文本。

## 📦 安装

将本仓库克隆到 AstrBot 插件目录（需要 AstrBot `>=4.24.0`）：

```bash
cd /AstrBot/data/plugins
git clone https://github.com/maolbsMd/astrbot_plugin_snippet_router.git
```

安装依赖（通常 AstrBot 会自动依据 `requirements.txt` 安装 `aiohttp>=3.9`），随后在 AstrBot WebUI 插件管理页启用并配置。

## ⚙️ 配置项

| 配置项 | 说明 | 默认值 |
| --- | --- | --- |
| `decision_backend` | 判定后端：`jev` 或 `gemini` | `jev` |
| `typesafe_api_key` | TypeSafe (Jev) API Key，在 api.typesafe.ai 获取 | 空 |
| `api_url` | Jev 请求地址，支持反代/转发网关，自动补全路径；非本机地址的 `http://` 会被强制升级为 `https` | `https://api.typesafe.ai/v1/systemone` |
| `allow_insecure_http` | 允许明文 `http`（仅内网网关且网络可信时开启） | `false` |
| `jev_model` | Jev 判定模型版本 | `jev-latest` |
| `gemini_api_key` | Google AI Studio API Key（仅 `gemini` 后端使用） | 空 |
| `gemini_model` | Gemini 判定模型（自动去除 `models/` 前缀） | `gemini-decision-1` |
| `gemini_api_url` | Gemini Decisions 地址，填域名自动补 `/v1beta/decisions`，填 `.../v1beta` 自动补 `/decisions` | `https://generativelanguage.googleapis.com/v1beta` |
| `gemini_multimodal` | 多模态判定：图片/语音一并送 Gemini 判定（仅 `gemini` 后端；最多 4 个） | `true` |
| `media_max_mb` | 单个图片/语音上限（MB，1~20）；单次请求媒体总量固定上限 14MB | `10.0` |
| `jev_timeout` | 单次判定超时（秒，0.5~10） | `3.0` |
| `min_confidence` | 最低置信度（0~1），低于此值不切换代理 | `0.55` |
| `share_context_with_jev` | 判定时是否附带近期对话原文（会发送到判定接口指向的第三方服务） | `false` |
| `skip_commands` | 以 `/` 开头的指令消息不送判定 | `true` |
| `only_wake_in_group` | 群聊仅 @bot / 引用 bot / 唤醒前缀的消息才判定；私聊始终判定 | `true` |
| `history_rounds` | 附带多少轮历史对话；`-1` 表示取上限 50 轮 | `2` |
| `max_concurrency` | 向判定后端发起的最大并发请求数（1~32） | `4` |
| `default_cache_ttl_sec` | 默认服务商 Prompt Cache 寿命（秒，0~86400） | `300` |
| `provider_cache_ttl` | 按 Provider 单独覆写缓存寿命（如 DeepSeek 设为 `14400`） | `[]` |
| `recent_route_window` | 回传给判定后端的近期成功路由轨迹长度（0~20） | `4` |
| `custom_policies` | 注入判定后端的自定义路由权衡策略列表 | `[]` |
| `agents` | 子代理定义列表（见下） | `[]` |

### 子代理（`agents`）字段

| 字段 | 说明 |
| --- | --- |
| `name` | 代理唯一标识，作为判定 choice 选项名，如 `coder` / `math_tutor`；重名时只保留第一个 |
| `desc` | 意图描述，用于判定后端区分不同代理场景，各代理描述越互斥越准确 |
| `persona_id` | 路由人设：绑定 AstrBot 已有人设（留空则沿用当前会话人设；若与当前全局人设相同会自动跳过防重复） |
| `replace_global_persona` | 替换全局人设：默认 `false`（句末临时分片注入，不改 `system_prompt`）；开启后用路由人设替换本轮全局人设段落，保留记忆/技能插件注入（建议绑定独立模型以保护缓存） |
| `provider_id` | 绑定模型 Provider（留空则沿用当前会话模型） |
| `fallback_provider_ids` | 兜底模型列表：首选不存在或调用失败时按顺序重试；全不可用则沿用当前会话模型 |
| `system_prompt` | 追加指令：该代理专属附加指令（始终以句末 `.mark_as_temp()` 临时分片注入） |
| `tool_filter_mode` | 工具过滤模式：`whitelist`（白名单，仅放行所选）或 `blacklist`（黑名单，排除所选并放行其余） |
| `tools` | 工具列表：插件启动时自动读取所有已加载的单个函数工具与 MCP 工具供多选（底层仍兼容插件名）；白名单下 `*` = 全放行、空列表 = 全禁用；黑名单下空列表 = 全放行、`*` = 全禁用 |

> **工具过滤说明**：同时支持精确工具名（如 `web_search`）和插件名（如 `astrbot_plugin_search`）。在白名单模式下，无法解析归属插件的工具会按 `fail-closed` 原则默认裁掉；在黑名单模式下，仅精确匹配排除列表中的工具会被移除。

## 💡 实战案例：用本插件复刻 Amadeus 分层人格架构

开源项目 [Akatosh6DW/Amadeus](https://github.com/Akatosh6DW/Amadeus) 采用「**轻量核心人格常驻 + 按场景动态加载独立 Persona Skill**」的分层设计（原版使用本地 `bge-small-zh + BM25` 检索 8 个场景技能，未命中时走 `noSkill`）。借助本插件的「**全局人设常驻缓存 + 句末临时分片注入**」，无需修改任何代码即可在 AstrBot 中以 **Gemini Decision 1** 完整复刻这套架构：

### 1. 人设分层拆分（1 个全局核心 + 8 个场景分片）

在 AstrBot WebUI「人格设定」中新建一个独立文件夹（如 `Amadeus`），将原项目 [`prompts/`](https://github.com/Akatosh6DW/Amadeus/tree/main/prompts) 与 [`skills/persona/`](https://github.com/Akatosh6DW/Amadeus/tree/main/skills/persona) 去掉桌面端 Live2D / JSON 输出字段后拆分导入：

- **全局默认人设（常驻 `system_prompt` 前缀）**：合并 `persona-kernel.zh.txt` + `natural-dialogue-style.zh.txt`（精炼核心底色与对话节奏，跨路由共享前缀缓存）。
- **8 个场景分片人设（按需句末注入）**：分别对应原项目 `skills/persona/` 下的 8 个 `SKILL.txt`（外号与宅梗、熟人玩笑吐槽、夸奖与亲密、痛苦与安抚、重大失去离别、科学假设推理、技术纠错争论、突破与惊喜）。

### 2. 插件路由配置（9 条路由 = 8 场景 + 1 条 `normal` 兜底）

- 判定后端：`gemini`（`gemini-decision-1`）
- 推荐参数：`share_context_with_jev = true`、`history_rounds = 2~3`、`min_confidence = 0.35~0.45`（多选项场景下避免模糊短句因门槛过高漏判）
- 所有子代理的 **`replace_global_persona`（替换全局人设）保持关闭**：

| `name` | `persona_id`（场景分片） | `desc`（提炼自原版 `manifest.json` 正反例） | 推荐模型与工具 |
| --- | --- | --- | --- |
| `normal` | *(留空，还原原版 `noSkill`)* | 普通日常聊天、问候、简单问答、查资料/天气/时间、普通任务求助、晚安/重启/备份等常规对话 | 日常主力模型；按需开放工具 |
| `alias_otaku` | `Amadeus-外号与宅梗` | 直接用克里斯蒂娜、助手、The Zombie、僵尸、天才变态少女等外号叫她，或点破 @channel、栗悟饭和龟波气功等宅文化隐私（排除：客观讨论概念、紧急危险场景） | 日常模型 |
| `banter` | `Amadeus-熟人玩笑吐槽` | 以轻松、中二、夸张或熟人式方式开玩笑、演凤凰院凶真、胡闹逗她（排除：痛苦求助、严肃排错、真实冲突） | 日常模型 |
| `intimacy` | `Amadeus-夸奖与亲密` | 真诚夸奖她、感谢长期陪伴、表达喜欢/亲近或看穿她嘴硬心软（排除：普通礼貌致谢、任务结果反馈） | 日常 / 细腻模型 |
| `distress` | `Amadeus-痛苦与安抚` | 表达焦虑、疲惫、失眠、孤独、害怕、自责、崩溃或需要陪伴安抚（排除：普通抱怨如报错烦、下雨麻烦） | 细腻度高的模型；可关闭重型工具 |
| `major_loss` | `Amadeus-重大失去离别` | 严肃谈到永久失联、删除 Amadeus、不可逆牺牲或重大离别（排除：晚安、重启应用、短暂离开、删测试数据） | 细腻度高的模型 |
| `science` | `Amadeus-科学假设推理` | 讨论物理、脑科学、实验设计、假说验证、时间旅行或装置可行性（排除：具体代码报错/参数核对、普通软件操作） | 强推理模型；开放搜索/学术工具 |
| `tech_debate` | `Amadeus-技术纠错争论` | 要求检查代码、API 协议、参数配置、排查 bug 根因或严格指出论证漏洞（排除：纯科学畅想、闲聊、情绪倾诉） | 强代码/推理模型；开放开发工具 |
| `breakthrough` | `Amadeus-突破与惊喜` | 宣布关键 bug 修好、实验/训练成功、链路跑通或发现推翻原假设的新证据（排除：仍在失败、微小改动、普通礼貌夸奖） | 推理 / 日常模型 |

### 3. 搭配 `custom_policies` 保护缓存与优先级

```text
1. 冲突优先级：痛苦安抚(distress) 与重大失去(major_loss) > 技术排错/科学推理(tech_debate/science) > 外号/亲密(alias_otaku/intimacy) > 玩笑吐槽(banter) > 普通对话(normal)
2. 普通问候、日常事务和信息查询优先路由到 normal，不要强行归入情绪或专业场景
3. 连续技术排错(tech_debate)或科学讨论(science)且 cache_alive=true 时，短追问优先沿用原路由；明确转入情绪倾诉或闲聊调侃时立即切换
```

> **效果优势**：把 `normal / alias_otaku / banter / intimacy` 绑在同一日常模型、把 `science / tech_debate` 绑在同一推理模型时，同模型内切换场景不会修改 `system_prompt` 前缀，**Prompt Cache 几乎全量命中**；每轮仅按需在句末临时挂载几百字的当前场景指引，既避免 30KB 长人设稀释模型注意力，又能做到不同场景自动切换说话策略与模型能力。

## 🔀 工作流程

```text
用户消息（文本 / 纯图片 / 纯语音 / 引用媒体）
   │
   ▼
[Stage 1: on_message_route]
   ├─ 跳过 / 开头指令（skip_commands）
   ├─ 群聊检查是否真正 @bot / 引用 bot / 唤醒前缀（only_wake_in_group）
   ├─ 检查熔断器（连续失败 3 次熔断 60 秒）
   ├─ 组装受控长度的对话上下文（≤ 6000 字符）+ 缓存状态快照 + 媒体块（≤ 4 个，总计 ≤ 14MB）
   └─ 调用 Jev / Gemini Decision（并发信号量限流，Gemini 400 多模态自动退回纯文本）
         │
         ├─ 命中且置信度 ≥ min_confidence：写入 event extra（selected_provider + 路由决策）
         └─ 未命中 / 低于阈值 / 异常：无感走 AstrBot 默认主流程
   │
   ▼
[Stage 2: on_llm_request (priority=100)]
   └─ 按 tool_filter_mode 与 tools 构造全新、排序稳定的 ToolSet 实例（不原地修改原 ToolSet）
   │
   ▼
[Stage 3: on_llm_request (priority=-100)]
   └─ 校验是否与全局人设重复；按 replace_global_persona 决定替换全局人设或随 system_prompt
      一起生成 TextPart.mark_as_temp() 追加到 extra_user_content_parts
   │
   ▼
[Stage 4 & 5: on_llm_response / on_agent_done]
   └─ 若首选 Provider 返回 role == "err"，按 fallback_provider_ids 顺序重试（透传临时分片）
      并在 on_agent_done 将本轮写入历史的错误文本修正为兜底结果，同时刷新服务商缓存活跃计时
```

## 🧱 模块结构

```text
astrbot_plugin_snippet_router/
├── logo.png
├── metadata.yaml
├── _conf_schema.json
├── requirements.txt
├── README.md
├── LICENSE
├── .gitignore
├── main.py
└── router_core/
    ├── __init__.py
    ├── constants.py          # 常量、上限与 event extra 键
    ├── models.py             # AgentConfig / RouterConfig / RouteDecision / MediaBlock
    ├── config.py             # 配置解析、数值钳制、agents 解包去重、URL 规范化与 HTTPS 升级
    ├── circuit_breaker.py    # 连续失败熔断器与会话级 LastAgentLRU
    ├── cache_tracker.py      # 按服务商独立的缓存寿命追踪与近期路由轨迹窗口
    ├── wake_guard.py         # 指令拦截、纯媒体检测与群聊唤醒守卫
    ├── media.py              # 多模态媒体收集（单文件与总量限制、SSRF 防护）
    ├── state_builder.py      # 判定上下文文本组装与历史折叠
    ├── backends.py           # Jev / Gemini Decision 1 判定后端与 HTTP 会话管理
    ├── tool_filter.py        # 非原地、稳定排序的黑白名单 ToolSet 过滤器
    ├── snippet_injector.py   # 人设自动去重、全局人设段落替换与句末 .mark_as_temp() 分片注入
    └── failover.py           # Provider 链解析、错误重试与历史修正
```

## 🔒 隐私与安全

- **对话上下文出站**：`share_context_with_jev` 默认关闭；开启后将把近期对话原文发送至判定接口，群聊历史可能包含其他成员消息，请确保接收服务可信。
- **API Key 与传输安全**：WebUI 中两个 API Key 均标记为 `secret` 字段；非本机回环地址（`localhost` / `127.0.0.1` / `::1`）的 `http://` 默认强制升级为 `https://`，仅在显式开启 `allow_insecure_http` 时放行明文。
- **媒体安全**：多模态收集仅读取本地路径或 `data:` URI，不主动抓取远程 `http(s)://` URL，避免将任意消息链接转化为服务端请求（SSRF）。
- **稳定性护栏**：限制判定并发数（`max_concurrency`）、单次读取响应体上限 64KB、超长上下文截断 6000 字符，以及连续失败熔断自动降级。

## 👥 作者

maolbsMd

## 📄 License

[MIT](LICENSE)
