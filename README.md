# N12 Jetson Agent

The agent selects read-only probes and returns a JSON diagnosis with `status`, `action_code`, `evidence_ids` and `summary`. Action codes are recommendations. Each request starts a new trace.

## Runtime

| Mode | Description |
|---|---|
| `test` | Scripted replies. With replay telemetry, no model server or board is required. |
| `local` | OpenAI-compatible llama-server on `127.0.0.1:8080` by default. |
| `deepseek` | Remote API. Set `DEEPSEEK_API_KEY`; optional `DEEPSEEK_MODEL` and `DEEPSEEK_BASE_URL`. |

From the submodule root:

```bash
uv sync --frozen --group dev
.venv/bin/python -m pytest -q
.venv/bin/python -m n12_agent --backend test --telemetry replay --scenario memory_growth --pretty --trace
.venv/bin/python -m n12_agent --backend test --chat
```

The [standalone server](runtime/README.md) uses [local GGUF weights](models/README.md). The parent project deploys a separate launcher at `~/projects/N12/chat` on Jetson, with a shared server on port 18080. Only that launcher provides model switching.

## Telemetry

`--telemetry replay` reads a scenario or snapshot. `--telemetry jetson` reads the board. The monitored application has its own health port, separate from the model server.

| Tool | Arguments | Readings |
|---|---|---|
| `get_service_health` | `--health-port`, `--health-path /health` | HTTP status and latency |
| `get_process_memory_history` | `--pid`, `samples=5` (3–10) | RSS samples and change in KiB |
| `get_gpu_and_power` | — | GPU load, frequency and power rails |
| `get_jetson_status` | — | Load, RAM, disk, thermal zones and fan |
| `get_top_processes` | `by=cpu` or `rss`, `limit=5` (1–10) | Processes ranked by CPU or RSS |
| `get_service_logs_tail` | `--log-path`, `lines=20` (1–100) | Log tail, warning and error counts |

## Chat and logs

| Command | Description |
|---|---|
| `/tools`, `/status` | Local tool list and current settings. |
| `/chain`, `/last` | Replay the last trace; `/last` adds raw observations. |
| `/again` | Execute the previous question again. |
| `/trace on`, `/trace off` | Show or hide live calls. Errors remain visible. |
| `/profile` | Change instructions, not the resident weights. |
| `/clear`, `/quit` | Clear the window and history, or exit. |

Single requests print JSON by default. `--pretty` prints a summary, `--trace` writes the trace to stderr and `--log PATH` appends JSONL. Exit codes: 0 for a reply including `unresolved`, 1 for a failed run, 2 for invalid CLI arguments.

With the local backend, `--cache-mode off` disables prompt reuse, `within` permits reuse after the first turn and `prefix` also permits cross-request reuse. Neither readings nor diagnoses are cached as answers.

## Replay scoring

From the submodule in the parent checkout, with the standalone server running:

```bash
.venv/bin/python -m scripts.eval_tool_calling ../../data_generation/data/v6/test.jsonl --profile base --log outputs/base.jsonl
```

Plans include argument values, call counts and dependencies. The paper uses the parent project's `orin/replay.py` for board timing and energy measurements.

## File guide

### `platforms/jetson/agent_and_chat/`

| File | Description |
|---|---|
| [pyproject.toml](pyproject.toml) | Define the agent package, Python requirements and development dependencies. |
| [uv.lock](uv.lock) | Pin the versions installed by uv for the agent and CLI. |
| [.env.example](.env.example) | Show optional backend settings for local development. |
| [.gitignore](.gitignore) | Keep local credentials, weights and runtime output out of Git. |

### `platforms/jetson/agent_and_chat/n12_agent/`

| File | Description |
|---|---|
| [__init__.py](n12_agent/__init__.py) | Export the public types, prompt builder and evidence validator. |
| [__main__.py](n12_agent/__main__.py) | Parse CLI options and route a request to one diagnosis or an interactive session. |
| [agent.py](n12_agent/agent.py) | Register six tools, run one diagnosis, validate citations and record the trace. |
| [backends.py](n12_agent/backends.py) | Build the local or remote client, or supply a scripted offline test model. |
| [prompts.py](n12_agent/prompts.py) | Choose the system instructions for each profile. Base and LoRA share a prompt. |
| [schemas.py](n12_agent/schemas.py) | Define the diagnosis, observations and run log; reject unsupported evidence IDs. |
| [telemetry.py](n12_agent/telemetry.py) | Implement the same six probes for replay snapshots and live Jetson readings. |
| [plan.py](n12_agent/plan.py) | Score tool names, arguments, dependencies, citations and summary content against a case. |

### `platforms/jetson/agent_and_chat/n12_chat/`

| File | Description |
|---|---|
| [__init__.py](n12_chat/__init__.py) | Mark the terminal interface as a separate Python package. |
| [chat_session.py](n12_chat/chat_session.py) | Route slash commands, run new questions and review the previous diagnosis. |
| [terminal_window.py](n12_chat/terminal_window.py) | Draw the scrollable terminal, edit input and select a model by number or arrow keys. |
| [tool_catalog.py](n12_chat/tool_catalog.py) | Answer capability questions locally and flag missing probe settings. |
| [tool_chain.py](n12_chat/tool_chain.py) | Match tool starts to results by evidence ID and replay each round without new probes. |

### `platforms/jetson/agent_and_chat/scripts/`

| File | Description |
|---|---|
| [eval_tool_calling.py](scripts/eval_tool_calling.py) | Evaluate agent traces against frozen replay cases and summarize their scores. |
| [start_server.sh](scripts/start_server.sh) | Start the standalone development server on port 8080 with Q8 KV cache by default. |

### `platforms/jetson/agent_and_chat/tests/`

| File | Description |
|---|---|
| [conftest.py](tests/conftest.py) | Isolate tests from local environment files. |
| [test_agent.py](tests/test_agent.py) | Check the diagnostic loop, retries, tool records and evidence validation. |
| [test_backends.py](tests/test_backends.py) | Check model selection and backend configuration. |
| [test_cli.py](tests/test_cli.py) | Check command routing, plain chat, tool traces and error reporting. |
| [test_eval_tool_calling.py](tests/test_eval_tool_calling.py) | Check replay scoring and aggregation. |
| [test_schemas_and_prompts.py](tests/test_schemas_and_prompts.py) | Check structured outputs, evidence rules and prompt profiles. |
| [test_telemetry.py](tests/test_telemetry.py) | Check replay and device probe behavior using controlled inputs. |
