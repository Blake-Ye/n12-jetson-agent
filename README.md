# N12 Jetson Agent · Jetson 诊断工具

The agent selects read-only probes and returns a JSON diagnosis with `status`, `action_code`, `evidence_ids` and `summary`. Action codes are recommendations. Each request starts a new trace.

Agent 选择只读探针，返回状态、建议动作、证据编号和摘要。动作代码不会触发系统操作。每次请求独立记录。

## Runtime / 运行环境

| Mode / 模式 | English | 中文 |
|---|---|---|
| `test` | Scripted replies. With replay telemetry, no model server or board is required. | 固定回答。搭配回放数据时无需模型服务或开发板。 |
| `local` | OpenAI-compatible llama-server on `127.0.0.1:8080` by default. | 默认连接本机 8080 端口的 llama-server。 |
| `deepseek` | Remote API. Set `DEEPSEEK_API_KEY`; optional `DEEPSEEK_MODEL` and `DEEPSEEK_BASE_URL`. | 远程接口，使用左列环境变量设置密钥、模型和地址。 |

From the submodule root / 在本子模块根目录执行：

```bash
uv sync --frozen --group dev
.venv/bin/python -m pytest -q
.venv/bin/python -m n12_agent --backend test --telemetry replay --scenario memory_growth --pretty --trace
.venv/bin/python -m n12_agent --backend test --chat
```

The [standalone server](runtime/README.md) uses [local GGUF weights](models/README.md). The parent project deploys a separate launcher at `~/projects/N12/chat` on Jetson, with a shared server on port 18080. Only that launcher provides model switching.

[独立服务](runtime/README.md)加载[本地 GGUF 权重](models/README.md)。主项目在 Jetson 上部署的 `~/projects/N12/chat` 使用 18080 端口的共享服务。模型切换由板端启动器提供。

## Telemetry / 遥测

`--telemetry replay` reads a scenario or snapshot. `--telemetry jetson` reads the board. The monitored application has its own health port, separate from the model server.

`replay` 读取场景或快照，`jetson` 读取板端设备。被监测应用的健康端口与模型服务端口独立。

| Tool / 工具 | Arguments / 参数 | Readings / 读数 |
|---|---|---|
| `get_service_health` | `--health-port`, `--health-path /health` | HTTP status and latency / 状态码与响应时间 |
| `get_process_memory_history` | `--pid`, `samples=5` (3–10) | RSS samples and change in KiB / 驻留内存采样与变化量 |
| `get_gpu_and_power` | — | GPU load, frequency and power rails / GPU 负载、频率和各路功率 |
| `get_jetson_status` | — | Load, RAM, disk, thermal zones and fan / 负载、内存、磁盘、各温区和风扇 |
| `get_top_processes` | `by=cpu` or `rss`, `limit=5` (1–10) | Processes ranked by CPU or RSS / 按 CPU 或内存排序的进程 |
| `get_service_logs_tail` | `--log-path`, `lines=20` (1–100) | Log tail, warning and error counts / 日志末尾、警告和错误数 |

## Chat and logs / 对话与日志

| Command / 命令 | English | 中文 |
|---|---|---|
| `/tools`, `/status` | Local tool list and current settings. | 工具清单与当前配置，不发起诊断。 |
| `/chain`, `/last` | Replay the last trace; `/last` adds raw observations. | 回看上次调用；后者附原始观测。 |
| `/again` | Execute the previous question again. | 重新执行上一个问题。 |
| `/trace on`, `/trace off` | Show or hide live calls. Errors remain visible. | 开关实时调用记录，错误仍会显示。 |
| `/profile` | Change instructions, not the resident weights. | 更换提示配置，保留当前权重。 |
| `/clear`, `/quit` | Clear the window and history, or exit. | 清空窗口和输入历史，或退出。 |

Single requests print JSON by default. `--pretty` prints a summary, `--trace` writes the trace to stderr and `--log PATH` appends JSONL. Exit codes: 0 for a reply including `unresolved`, 1 for a failed run, 2 for invalid CLI arguments.

单次请求默认输出 JSON。`--pretty` 输出摘要，`--trace` 将调用记录写到标准错误，`--log PATH` 追加 JSONL。正常回复及 `unresolved` 返回 0，运行失败返回 1，参数解析错误返回 2。

With the local backend, `--cache-mode off` disables prompt reuse, `within` permits reuse after the first turn and `prefix` also permits cross-request reuse. Neither readings nor diagnoses are cached as answers.

本地后端的 `off` 关闭提示复用，`within` 从同题第二轮开始复用，`prefix` 允许跨题复用前缀。工具读数和最终诊断均重新获取。

## Replay scoring / 回放评分

From the submodule in the parent checkout, with the standalone server running / 在主仓库的本子模块目录中使用已启动的独立服务：

```bash
.venv/bin/python -m scripts.eval_tool_calling ../../data_generation/data/v6/test.jsonl --profile base --log outputs/base.jsonl
```

Plans include argument values, call counts and dependencies. The paper uses the parent project's `orin/replay.py` for board timing and energy measurements.

计划评分检查参数、调用次数和依赖顺序。论文中的板端计时与能耗采样由主项目部署的 `orin/replay.py` 完成。

## File guide / 文件索引

### `platforms/jetson/agent_and_chat/`

| File / 文件 | English | 中文 |
|---|---|---|
| [pyproject.toml](pyproject.toml) | Define the agent package, Python requirements and development dependencies. | 声明 Agent 及测试环境的 Python 版本和依赖。 |
| [uv.lock](uv.lock) | Pin the versions installed by uv for the agent and CLI. | 锁定 Agent 和 CLI 的依赖版本。 |
| [.env.example](.env.example) | Show optional backend settings for local development. | 本地后端配置示例。 |
| [.gitignore](.gitignore) | Keep local credentials, weights and runtime output out of Git. | 排除本地凭据、权重和运行输出。 |

### `platforms/jetson/agent_and_chat/n12_agent/`

| File / 文件 | English | 中文 |
|---|---|---|
| [__init__.py](n12_agent/__init__.py) | Export the public types, prompt builder and evidence validator. | 导出公共类型、提示词构造函数和证据校验器。 |
| [__main__.py](n12_agent/__main__.py) | Parse CLI options and route a request to one diagnosis or an interactive session. | 解析命令行参数，进入单次诊断或交互会话。 |
| [agent.py](n12_agent/agent.py) | Register six tools, run one diagnosis, validate citations and record the trace. | 注册六个工具，执行诊断，校验引用并记录调用过程。 |
| [backends.py](n12_agent/backends.py) | Build the local or remote client, or supply a scripted offline test model. | 连接本地或远程模型，或构造离线测试后端。 |
| [prompts.py](n12_agent/prompts.py) | Choose the system instructions for each profile. Base and LoRA share a prompt. | 按配置选择系统提示，Base 与 LoRA 共用短提示。 |
| [schemas.py](n12_agent/schemas.py) | Define the diagnosis, observations and run log; reject unsupported evidence IDs. | 定义诊断、观测和日志结构，校验证据编号。 |
| [telemetry.py](n12_agent/telemetry.py) | Implement the same six probes for replay snapshots and live Jetson readings. | 为回放快照和 Jetson 实时监测实现同一组工具。 |
| [plan.py](n12_agent/plan.py) | Score tool names, arguments, dependencies, citations and summary content against a case. | 核对工具、参数、依赖关系、引用和摘要。 |

### `platforms/jetson/agent_and_chat/n12_chat/`

| File / 文件 | English | 中文 |
|---|---|---|
| [__init__.py](n12_chat/__init__.py) | Mark the terminal interface as a separate Python package. | 终端对话包。 |
| [chat_session.py](n12_chat/chat_session.py) | Route slash commands, run new questions and review the previous diagnosis. | 处理窗口命令、提交问题并保留上次诊断。 |
| [terminal_window.py](n12_chat/terminal_window.py) | Draw the scrollable terminal, edit input and select a model by number or arrow keys. | 处理终端绘制、滚动、输入编辑和模型选择。 |
| [tool_catalog.py](n12_chat/tool_catalog.py) | Answer capability questions locally and flag missing probe settings. | 本地回答工具清单问题，标记缺少的配置。 |
| [tool_chain.py](n12_chat/tool_chain.py) | Match tool starts to results by evidence ID and replay each round without new probes. | 按证据编号匹配请求与结果，按轮次回放调用。 |

### `platforms/jetson/agent_and_chat/scripts/`

| File / 文件 | English | 中文 |
|---|---|---|
| [eval_tool_calling.py](scripts/eval_tool_calling.py) | Evaluate agent traces against frozen replay cases and summarize their scores. | 使用固定案例评估调用过程并汇总成绩。 |
| [start_server.sh](scripts/start_server.sh) | Start the standalone development server on port 8080 with Q8 KV cache by default. | 启动独立开发服务，默认端口 8080，KV 缓存为 Q8。 |

### `platforms/jetson/agent_and_chat/tests/`

| File / 文件 | English | 中文 |
|---|---|---|
| [conftest.py](tests/conftest.py) | Isolate tests from local environment files. | 避免测试读取本地凭据。 |
| [test_agent.py](tests/test_agent.py) | Check the diagnostic loop, retries, tool records and evidence validation. | 检查诊断循环、重试、调用记录和引用。 |
| [test_backends.py](tests/test_backends.py) | Check model selection and backend configuration. | 检查模型与后端配置。 |
| [test_cli.py](tests/test_cli.py) | Check command routing, plain chat, tool traces and error reporting. | 检查命令、纯文本会话、调用链和错误输出。 |
| [test_eval_tool_calling.py](tests/test_eval_tool_calling.py) | Check replay scoring and aggregation. | 检查回放评分和汇总。 |
| [test_schemas_and_prompts.py](tests/test_schemas_and_prompts.py) | Check structured outputs, evidence rules and prompt profiles. | 检查输出结构、证据规则和提示配置。 |
| [test_telemetry.py](tests/test_telemetry.py) | Check replay and device probe behavior using controlled inputs. | 用受控输入测试回放和硬件探针。 |
