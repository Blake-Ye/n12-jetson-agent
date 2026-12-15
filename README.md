# N12 Jetson Agent

A **strictly read-only PydanticAI diagnostic agent** running on **NVIDIA Jetson Orin Nano Super 8GB** (7.2 GiB unified memory, CUDA `llama-server`) for the N12 energy-efficiency and training-payback experiment: comparing **Base**, **Prompt**, and **LoRA** profiles on the same small model backbone.

## Six read-only tools

The agent returns JSON with status, action, evidence IDs and a summary. Base and LoRA share the short prompt. Prompt adds thresholds and examples. The replay engine and the closed-loop evaluator use the same six tools.

| Tool Name | Arguments & Constraints | Telemetry Collected |
| --- | --- | --- |
| `get_service_health` | — | Probes the local HTTP health endpoint (`127.0.0.1:<health_port><health_path>`), returning `state`, `http_status`, `latency_ms`, or failure `reason`. |
| `get_process_memory_history` | `samples: int = 5` (`3..10`) | Samples `VmRSS` for the target PID across a short window, returning `offsets_s`, `rss_kib`, and `delta_kib` (with PID identity verification). |
| `get_gpu_and_power` | — | Reads Jetson GPU load, GPU frequency (MHz), INA3221 power rails (`power_mw`, `total_power_mw`), and `nvpmodel` power mode. |
| `get_jetson_status` | — | Reads `load_1m`, `mem_available_kib`, root `disk_used_percent`, CPU/GPU/SoC temperatures (`temperatures_c`), `fan_rpm`, and `nvme_temp_c`. |
| `get_top_processes` | `by: "cpu" \| "rss" = "cpu"`, `limit: int = 5` (`1..10`) | Lists the top N local processes sorted by CPU or RSS. |
| `get_service_logs_tail` | `lines: int = 20` (`1..100`) | Reads the last N lines of the configured service log file and counts `error_count` and `warn_count`. |

### Future Hardware Extensions

**ESP32 node telemetry/sensors** and **USB/CSI camera inspection** are intentionally excluded from the current local-only Jetson phase and reserved as **Future Hardware Extensions**, which can plug into the same `Telemetry` protocol and `ToolObservation` schema once peripherals are attached.

## Model Backends (`local` vs `deepseek` vs `test`)

| Backend | Target Runtime | Default Model | Configuration |
| --- | --- | --- | --- |
| `local` | Jetson Orin CUDA `llama-server` (`http://127.0.0.1:<port>/v1`) | `Qwen3-1.7B` | `--model`, `--model-port` (default `8080`), `--base-url` |
| `deepseek` | DeepSeek OpenAI-compatible API (`https://api.deepseek.com/v1`) | `deepseek-v4-flash` (or `--model deepseek-flash`) | `DEEPSEEK_API_KEY` env var (or `--api-key`), optional `DEEPSEEK_BASE_URL` / `--base-url` |
| `test` | Offline PydanticAI `TestModel` | `test-model` | Zero-cost local integration and unit testing |

## Local Development & Testing

Run from the repository root (`Jetson/`). Requires Python `>=3.10` and `pydantic-ai-slim[openai]` (plus `pytest` for tests):

```bash
# Run the full offline test suite
.venv/bin/pytest -v

# Single-shot offline diagnosis (prints RunRecord JSON; --trace prints tool trace to stderr)
.venv/bin/python -m n12_agent "Check service health and process memory trend." \
  --backend test --telemetry replay --scenario memory_growth \
  --profile base --trace

# Human-readable output (--pretty) with JSONL log append
mkdir -p outputs
.venv/bin/python -m n12_agent "Is the service health endpoint timing out?" \
  --backend test --telemetry replay --scenario service_unresponsive \
  --case-id demo-001 --pretty --trace --log outputs/requests.jsonl
```

## Jetson Local `llama-server` & Live Telemetry

Start the CUDA-enabled `llama-server` matching JetPack/CUDA on Jetson Orin (pin the GGUF model file and `llama.cpp` revision for formal energy measurements, and keep only one model server resident at a time):

```bash
./scripts/start_server.sh
# Defaults to Qwen3-1.7B-Q4_K_M.gguf on 127.0.0.1:8080, CTX=4096, --jinja --reasoning-budget 0
```

Compare `base`, `prompt`, and `lora` on replay or live read-only Jetson telemetry (all three profiles use the exact same `Qwen3-1.7B` backbone on port `8080`; swap the resident GGUF server when switching to the merged LoRA model):

```bash
# Replay comparison across all three profiles (same 1.7B backbone)
.venv/bin/python -m n12_agent "Check service health and process RSS trend." --backend local --profile base --scenario memory_growth --trace
.venv/bin/python -m n12_agent "Check service health and process RSS trend." --backend local --profile prompt --scenario memory_growth --trace
# After switching port 8080 to the LoRA-merged Qwen3-1.7B GGUF:
.venv/bin/python -m n12_agent "Check service health and process RSS trend." --backend local --profile lora --scenario memory_growth --trace

# Live read-only Jetson telemetry
.venv/bin/python -m n12_agent "Check service health and board temperatures." \
  --backend local --telemetry jetson --profile base \
  --pid "$N12_APP_PID" --health-port 8000 --health-path /health \
  --log-path /var/log/n12-service.log \
  --case-id pilot-001 --log outputs/requests.jsonl --trace

# Interactive diagnostic REPL
.venv/bin/python -m n12_agent --chat --backend local --telemetry jetson --pid "$N12_APP_PID" --health-port 8000
```

## Dataset and evaluation

Use the [N12 workflow](../README.md) to build the frozen splits, train on Frigg, and compare the models. For deployment replay, start the matching model server and run this command from Jetson.

```bash
.venv/bin/python -m scripts.eval_tool_calling ../references/llm-tool-use-ft/data/sft_qwen3/test.jsonl --profile base --log outputs/base.jsonl
```

Use the same model for base and prompt. Switch to the merged model before selecting lora. Tool sets ignore order. The plan metric also checks arguments, multiplicity and required dependencies. Keep board measurements separate from workstation measurements.

## Log Fields & Exit Codes

- Single-shot runs print `RunRecord` JSON (or a compact summary with `--pretty`) and append to JSONL when `--log <path>` is given. `answered`, `replied`, and `unresolved` exit with code `0`; `failed` and CLI/runtime errors exit with code `1`.
- `RunRecord` captures `run_id`, `case_id`, `group_id`, `profile`, `backend`, `model`, `telemetry_source`, `system_prompt_sha256`, `elapsed_ms`, `prompt_tokens`, `completion_tokens`, `tool_calls`, `retries`, `outcome`, `path`, `diagnosis`, `failure`, `observations`, and `events`.
- External power-meter energy logs align to request records via `case_id`, `run_id`, and `elapsed_ms`.

## Local llama.cpp KV cache

Use `--cache-mode off`, `--cache-mode within` or `--cache-mode prefix` with the local CLI, chat or evaluation script. The three explicit modes use temperature 0, a 256-token cap and non-thinking chat. Omit the flag to leave server defaults alone. Within starts each task with cache_prompt=false, then reuses its history. Prefix also permits reuse on the first request. Neither tool responses nor final diagnoses are memoized.

Logs include cache_turns, prompt_tokens (logical), cached_tokens and prefill_tokens (logical minus cached) even when a later turn fails. Use a llama-server that reports usage.prompt_tokens_details.cached_tokens. Other OpenAI-compatible endpoints can silently report zero. Native tool turns require disabling the local JSON-only response grammar. Pydantic still validates the final diagnosis. The optional grounded profile removes example measurements from the parallel demonstration. It remains experimental.

The `grounded_short` profile additionally removes the two routing lines about parallelism and conditional execution. The stop rule remains. Use it as a validation candidate, not a guaranteed replacement for the default profile. For a resident local server on port 18080:

```bash
.venv/bin/python -m n12_agent 'Check GPU load and power.' --model-port 18080 --cache-mode prefix --telemetry jetson --profile grounded_short
```
