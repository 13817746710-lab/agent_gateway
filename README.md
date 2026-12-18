# LLM Gateway Test（独立 FastAPI 实现）


## 目录结构

```
agent_gateway/
├── run.py                     # 启动入口（python run.py [--config] [--host] [--port]）
├── config.example.yaml        # 配置模板（复制为 config.yaml 使用）
├── config.yaml                # 本地配置
├── requirements.txt           # 运行依赖
├── pyproject.toml             # 项目元数据（含 [project.optional-dependencies].dev 测试依赖） / pytest / ruff 配置
├── smoke_test.py              # 进程级端到端冒烟测试（假上游 + 真实 HTTP）
├── gateway/
│   ├── __init__.py
│   ├── asgi.py                # ASGI 应用入口（uvicorn gateway.asgi:app）
│   ├── main.py                # create_app(): 装配服务、异常处理器、中间件、路由、lifespan
│   ├── config.py              # 配置加载、${ENV:-default} 展开、LLM 网关配置项
│   ├── models.py              # Pydantic 请求/响应模型（扩展字段原样保留）
│   ├── db.py                  # SQLite 持久化：llm_prompts / llm_usage_events / llm_stream_checkpoints
│   ├── utils.py               # LLMGatewayError 等统一错误类型、错误体、时间/常量时间比较
│   ├── auth.py                # 调用方 API Key 提取、常量时间校验、SHA-256 指纹
│   ├── runtime.py             # 令牌桶限流器、供应商并发限制器、模型别名路由、熔断器
│   ├── agent_runtime.py       # 上游供应商 HTTP 客户端（并发槽位、非流式请求 / 流式连接）
│   ├── services.py            # 网关编排：重试/降级、SSE 转发与检查点、结构化输出、Prompt、用量账本、预算
│   ├── deps.py                # FastAPI 依赖注入辅助
│   ├── middleware.py          # Trace（X-Trace-Id）与 CORS 辅助、统一 500 兜底
│   └── routers/
│       ├── auth.py            # GET /v1/models
│       ├── runs.py            # POST /v1/chat/completions、POST /v1/responses
│       ├── threads.py         # /v1/prompts*（版本发布、查询、渲染）
│       ├── feedback.py        # /admin/usage、/admin/routes
│       └── misc.py            # /healthz、/readyz、/v1/streams/{request_id}/checkpoint
└── tests/
    ├── conftest.py            # 测试配置与 httpx ASGI/MockTransport 辅助
    └── test_llm_gateway.py    # 22 个用例覆盖九大作用 + 并发上限 + 用量预算
```

> 文件路径保持原项目布局，内部职责已替换为 LLM 网关实现，不再包含 Agent 线程/运行/反馈等旧功能。

## 快速开始

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt   # 运行依赖
pip install -e ".[dev]"           # 测试依赖（pytest / pytest-asyncio / httpx）

# 配置网关调用方密钥与上游供应商
export GATEWAY_API_KEY=your-gateway-key
export OPENAI_API_KEY=sk-...
# 在 config.yaml 中把 providers.openai.enabled 改为 true

python run.py --config config.yaml
# 或
uvicorn gateway.asgi:app --host 127.0.0.1 --port 8010
```

交互式文档：`http://127.0.0.1:8010/docs`（设置 `GATEWAY_ENABLE_DOCS=0` 可关闭）。

## 接口

所有 `/v1/*` 与 `/admin/*` 接口通过 `Authorization: Bearer <GATEWAY_API_KEY>` 或
`X-API-Key: <GATEWAY_API_KEY>` 鉴权；配置 `api_keys` 为空时进入本地匿名开发模式。

| 方法与路径 | 说明 |
| --- | --- |
| `POST /v1/chat/completions` | OpenAI 兼容对话补全，支持 `stream`、工具定义等扩展字段透传与 `gateway_prompt` |
| `POST /v1/responses` | OpenAI 兼容 Responses 接口，支持 `stream` 与 `gateway_prompt` |
| `GET /v1/models` | 列出配置的逻辑模型别名 |
| `POST /v1/prompts` | 发布 Prompt 模板版本（`activate` 控制是否设为当前激活版本） |
| `GET /v1/prompts` | 列出全部 Prompt 版本 |
| `GET /v1/prompts/{id}?version=` | 查询激活版本或指定版本 |
| `POST /v1/prompts/{id}/render` | 沙箱渲染预览（严格变量检查，缺少变量返回 422） |
| `GET /v1/streams/{request_id}/checkpoint` | 查询流检查点（仅在开启 `stream_checkpoint` 时保存正文） |
| `GET /admin/usage?limit=` | 查询最近用量/成本账本 |
| `GET /admin/routes` | 查看模型路由、熔断状态、并发上限与预算配置 |
| `GET /healthz`、`GET /readyz` | 存活与就绪探测 |

### 九大作用实现要点

1. **统一协议入口**：`/v1/chat/completions`、`/v1/responses`、`/v1/models`；除 `gateway_prompt`
   外请求扩展字段原样透传上游；未知字段通过 Pydantic `extra="allow"` 保留。
2. **凭证隔离与安全**：调用方只持有网关 Key；上游 Key 仅在网关出站请求头注入。Key 使用
   `hmac.compare_digest` 常量时间比对；用量账本只记录 16 位 SHA-256 指纹；按身份执行进程内令牌桶限流。
3. **模型别名与路由**：`models.<alias>.routes` 映射到 `provider + 真实模型`，支持 `priority` 与
   `weighted_round_robin`；过滤禁用供应商、不支持当前协议的路由与熔断中的供应商；
   未知别名返回 `404 model_not_found`，无健康路由返回 `503 no_healthy_route`。
4. **可靠性与容错**：路由内对可重试状态码（默认 `408/409/429/500/502/503/504`）或网络错误做有限次重试，
   带随机抖动的指数退避；普通 4xx 不重试；路由重试耗尽后自动降级到下一条候选路由；
   按供应商维护熔断器（连续失败达阈值后打开，冷却后半开试探）。流式请求仅在首个内容块发出前允许重试/降级。
5. **流式转发、取消与检查点**：SSE 逐块透传并设置 `Cache-Control: no-cache, no-transform` 与
   `X-Accel-Buffering: no`；每次转发检测客户端断开，断开立即停止并关闭上游；记录首 Token 延迟；
   解析流内用量与文本增量；可选按 `flush_interval_seconds` 保存检查点（上限 `max_chars`）。
6. **结构化输出治理**：非流式请求识别 `response_format.json_schema`（chat）或 `text.format.schema`
   （responses），剥离 Markdown 代码围栏、解析 JSON 并按 JSON Schema 校验；失败时附校验错误和 Schema
   要求模型修复，最多 `structured_output_retries` 次；仍失败返回 `422 invalid_model_output`。
   流式请求只透传 Schema，不在本地校验。
7. **Prompt 模板与版本**：模板支持多次发布版本并激活；`gateway_prompt` 在转发前渲染并注入
   chat 的 system/developer 消息或 responses 的 `instructions`；模板只支持 `{{ var }}` / `{{ a.b }}`，
   拒绝表达式与双下划线属性访问；用量账本记录 `prompt_id`、`prompt_version`。
8. **用量成本与观测账本**：每次模型调用（成功/失败/流式/非流式）写入一条 `llm_usage_events`，
   包含请求编号、密钥指纹、入口、请求别名、实际供应商/真实模型、输入/输出/缓存 Token、
   按真实模型单价计算的美元成本、总延迟、首 Token 延迟、重试/降级次数、状态码、错误类型、Prompt 版本；
   `X-Request-ID` 响应头用于串联日志；账本不保存消息正文、Prompt 正文与明文密钥。
9. **统一错误语义**：统一 OpenAI 风格错误对象 `{message, type, param, code, details?}`；
   `401` 密钥无效、`404` 模型别名/模板/检查点不存在、`422` 请求校验/模板渲染/结构化输出失败、
   `429` 限流/预算超支并带 `Retry-After`、`502` 上游失败、`503` 无健康路由/供应商繁忙；
   流开始后的错误以 SSE 错误事件 + `data: [DONE]` 返回。

### 可选治理扩展

- **供应商并发上限**（`concurrency.max_per_provider`，默认 `10`，`0` 为不限）：每个供应商维护
  进程内并发槽位，Agent 多分支并行调用时防止瞬间打爆上游；槽位耗尽时该路由视为繁忙（503），
  自动降级到下一候选路由；流式连接占用槽位直到流关闭。单个供应商可用 `providers.<name>.max_concurrency` 覆盖全局值。
- **用量预算**（`budget.enabled`，默认关闭）：按调用方身份在滑动窗口（`window_seconds`）内聚合
  Token 与美元成本，超过 `max_total_tokens` 或 `max_cost_usd` 时返回 `429 budget_exceeded`
  并带 `Retry-After`（= 窗口内最早一条记录过期所需秒数）。采用"后置入账、下次拦截"模型：
  本次调用完成后入账，下一次超限请求在执行前被拦；拦截本身也记入账本（0 Token / 0 成本），便于观察预算压力。

## 配置说明（`config.yaml`）

| 配置键 | 默认 | 说明 |
| --- | --- | --- |
| `server.host` / `server.port` | `127.0.0.1` / `8010` | 监听地址与端口（可被 `GATEWAY_CODE_HOST/PORT` 覆盖） |
| `data_dir` | `./data` | SQLite 数据目录（存放 `gateway.db`） |
| `llm_gateway.service_name` | `deer-flow-llm-gateway` | 就绪探测返回的服务名 |
| `llm_gateway.api_keys` | `[]` | 调用方密钥列表，支持 `${ENV:-default}` 展开；为空时匿名开发 |
| `llm_gateway.structured_output_retries` | `1` | 结构化输出校验失败后的修复重试次数 |
| `llm_gateway.retry.max_attempts_per_route` | `2` | 单条路由最大尝试次数 |
| `llm_gateway.retry.base_delay_seconds` / `max_delay_seconds` | `0.25` / `4` | 指数退避基准与上限 |
| `llm_gateway.retry.retry_statuses` | 7 个状态码 | 可重试的上游 HTTP 状态码 |
| `llm_gateway.circuit_breaker.failure_threshold` / `cooldown_seconds` | `5` / `30` | 供应商熔断阈值与冷却时间 |
| `llm_gateway.rate_limit.enabled/requests_per_minute/burst` | `true` / `60` / `10` | 每身份令牌桶限流 |
| `llm_gateway.stream_checkpoint.enabled/flush_interval_seconds/max_chars` | `false` / `1` / `200000` | 流检查点（默认关闭，开启后保存输出正文） |
| `llm_gateway.concurrency.max_per_provider` | `10` | 每供应商并发上限（`0` 为不限；供应商可 `max_concurrency` 覆盖） |
| `llm_gateway.budget.enabled/window_seconds/max_cost_usd/max_total_tokens` | `false` / `86400` / `null` / `null` | 每调用方滑动窗口成本/Token 预算（默认关闭） |
| `llm_gateway.providers.<name>` | — | `base_url`、`api_key`、`enabled`、超时、`max_concurrency`、`extra_headers` |
| `llm_gateway.models.<alias>` | — | `strategy`（`priority`/`weighted_round_robin`）与 `routes`（`provider/model/weight/api`，`api` 取 `chat`/`responses`/`both`） |
| `llm_gateway.pricing.<real_model>` | — | `input_per_million`、`output_per_million`、可选 `cached_input_per_million`（预算按美元计费时必需） |

环境变量：`GATEWAY_CODE_CONFIG`、`GATEWAY_CODE_HOST`、`GATEWAY_CODE_PORT`、`GATEWAY_CODE_DATA_DIR`、
`GATEWAY_CORS_ORIGINS`、`GATEWAY_ENABLE_DOCS`；配置文件中可通过 `${VAR:-default}` 引用任意环境变量。

## 持久化表结构（SQLite，WAL 模式）

| 表 | 用途 |
| --- | --- |
| `llm_prompts` | Prompt 模板版本（`id + version` 主键、`is_active`、`role`、`content`） |
| `llm_usage_events` | 用量/成本账本（不含消息正文、Prompt 正文与明文密钥；预算窗口统计的数据源） |
| `llm_stream_checkpoints` | 流检查点（仅开启时保存模型输出正文） |

## 测试

```bash
# 全量 pytest（22 个用例，注入 httpx.MockTransport/异步假上游，无网络依赖）
.venv/bin/pytest -q

# 只跑单个用例
.venv/bin/pytest tests/test_llm_gateway.py::test_streaming_forwarding_usage_and_checkpoint -v

# 进程级端到端冒烟测试（启动假上游与真实 run.py 子进程）
.venv/bin/python smoke_test.py
```

`tests/test_llm_gateway.py` 覆盖：统一协议透传与协议过滤、鉴权/指纹/密钥隔离、限流、
优先级与加权轮询路由、重试与降级、熔断、SSE 转发与检查点、流中断不切换供应商、
结构化输出修复与 422、流式结构化直通、Prompt 版本/渲染沙箱/注入、
用量成本账本与隐私、统一错误语义、供应商并发上限（降级与 503）、
用量预算（Token 上限、成本上限、默认关闭与账本可见性）。

## 边界与取舍

- 网关不维护对话历史、不执行工具、不做多轮循环，每次请求独立。
- **不提供幂等重放**：重放需要缓存模型响应正文，与"网关不保存消息正文"的隐私边界冲突，
  且 LLM 调用本身非确定性，重复提交的副作用由执行工具的 Agent 运行时负责。调用方可基于
  响应头 `X-Request-ID` 与 `/admin/usage` 账本对账、去重。
- 限流器、并发限制器与熔断器为单进程内存实现；多副本部署需迁移到共享存储（如 Redis）。
- 用量预算为"后置入账、下次拦截"模型，并发请求可能产生小幅超支；多副本/多租户独立配额需进一步扩展。
- 用量账本与 Prompt 库使用 SQLite；高吞吐场景可替换为 PostgreSQL 等服务端数据库。
- 流式请求不做本地结构化输出校验；严格结构化协议建议使用非流式接口。
