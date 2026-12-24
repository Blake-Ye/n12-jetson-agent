"""Unified model backend factory for local llama-server, DeepSeek API, and offline tests."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Literal

from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai.models.test import TestModel
from pydantic_ai.providers.openai import OpenAIProvider

BackendKind = Literal["local", "deepseek", "test"]

DEFAULT_LOCAL_MODEL = "Qwen3-1.7B"
DEFAULT_DEEPSEEK_MODEL = "deepseek-chat"
DEFAULT_DEEPSEEK_BASE_URL = "https://api.deepseek.com/v1"


def _load_dotenv(env_path: Path | None = None) -> None:
    """Load KEY=VALUE pairs from `.env` without overriding existing environment variables."""
    if os.getenv("N12_DISABLE_DOTENV") == "1":
        return
    candidates = [env_path] if env_path is not None else [
        Path.cwd() / ".env",
        Path(__file__).resolve().parent.parent / ".env",
    ]
    for path in candidates:
        if path is None or not path.is_file():
            continue
        try:
            lines = path.read_text(encoding="utf-8").splitlines()
        except OSError:
            continue
        for raw_line in lines:
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            key = key.strip()
            value = value.strip().strip('"').strip("'")
            if key and value and key not in os.environ:
                os.environ[key] = value
        break


def build_model(
    backend: BackendKind,
    model_name: str | None = None,
    local_port: int = 8080,
    api_key: str | None = None,
    base_url: str | None = None,
) -> tuple[Any, str]:
    """Construct a PydanticAI model instance and return `(model, resolved_model_name)`."""
    if backend == "local":
        resolved_name = model_name or DEFAULT_LOCAL_MODEL
        resolved_base_url = base_url or f"http://127.0.0.1:{local_port}/v1"
        resolved_key = api_key or "local"
        provider = OpenAIProvider(base_url=resolved_base_url, api_key=resolved_key)
        # llama.cpp JSON grammar prevents native <tool_call> emission. Keep the
        # final diagnosis validated by PromptedOutput, without constraining tool turns.
        return OpenAIChatModel(resolved_name, provider=provider,
                               profile={"supports_json_object_output": False}), resolved_name

    # Only the remote teacher needs credentials. Local tests can run without a key.
    if backend == "deepseek":
        _load_dotenv()
        raw_key = (
            api_key if (api_key is not None and api_key.strip()) else os.getenv("DEEPSEEK_API_KEY")
        )
        resolved_key = raw_key.strip() if raw_key else ""
        if not resolved_key:
            raise ValueError("DEEPSEEK_API_KEY is required for deepseek backend (set in env or .env)")
        resolved_name = model_name or os.getenv("DEEPSEEK_MODEL") or DEFAULT_DEEPSEEK_MODEL
        resolved_base_url = base_url or os.getenv("DEEPSEEK_BASE_URL") or DEFAULT_DEEPSEEK_BASE_URL
        provider = OpenAIProvider(base_url=resolved_base_url, api_key=resolved_key)
        return OpenAIChatModel(resolved_name, provider=provider), resolved_name

    if backend == "test":
        return TestModel(), "test-model"

    raise ValueError(f"Unsupported backend: {backend!r}. Expected one of: local, deepseek, test")


# Each offline case fixes the probes, action and reply. No model server is involved.
_TEST_CASES = {
    "healthy": (
        ["get_service_health"], "none",
        "Health endpoint responds normally and system readings are healthy.",
    ),
    "memory_growth": (
        ["get_process_memory_history"], "inspect_memory",
        "Target process RSS increased steadily across the sampled window.",
    ),
    "service_unresponsive": (
        ["get_service_health"], "inspect_service",
        "Local service health endpoint timed out and is unresponsive.",
    ),
    "high_load": (
        ["get_gpu_and_power", "get_top_processes"], "inspect_hardware",
        "Sustained high CPU and GPU load observed without thermal warning.",
    ),
    "thermal_warning": (
        ["get_jetson_status"], "inspect_hardware",
        "Jetson thermal zones exceeded 80C threshold.",
    ),
    "info": (
        [], "none",
        "Read-only diagnostic agent ready; no telemetry probes were needed.",
    ),
}


def configure_test_model(model: Any, telemetry_kind: str, scenario: str) -> None:
    if not isinstance(model, TestModel) or model.custom_output_args is not None:
        return
    # A scripted reply cannot judge real hardware, even if a live probe succeeds.
    if telemetry_kind == "jetson":
        model.call_tools = ["get_jetson_status"]
        model.custom_output_args = {
            "status": "unresolved",
            "action_code": "collect_more_data",
            "evidence_ids": [],
            "summary": "Offline test model completed live-probe placeholder run.",
        }
        return
    status = scenario if scenario in _TEST_CASES else "healthy"
    tools, action, summary = _TEST_CASES[status]
    model.call_tools = list(tools)
    model.custom_output_args = {
        "status": status,
        "action_code": action,
        "evidence_ids": [f"E{i:03d}" for i in range(1, len(tools) + 1)],
        "summary": summary,
    }
