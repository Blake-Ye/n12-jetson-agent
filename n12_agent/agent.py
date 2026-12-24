"""PydanticAI 6-tool read-only diagnostic agent with evidence-grounding validation."""

from __future__ import annotations

import copy
import hashlib
import json
import threading
import time
import uuid
from dataclasses import dataclass, field
from typing import Annotated, Any, Callable, Literal

from pydantic import Field
from pydantic_ai import Agent, ModelRetry, PromptedOutput, RunContext, capture_run_messages
from pydantic_ai.models import ModelRequestParameters
from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai.models.test import TestModel
from pydantic_ai.providers.openai import OpenAIProvider
from pydantic_ai.usage import UsageLimits
from pydantic_ai.messages import (
    ModelMessage,
    ModelRequest,
    ModelResponse,
    RetryFeedbackPart,
    RetryPromptPart,
    SystemPromptPart,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)

from n12_agent.prompts import build_system_prompt
from n12_agent.schemas import (
    CacheMode,
    DiagnosisOutput,
    Outcome,
    Profile,
    RunRecord,
    ToolObservation,
    validate_diagnosis_evidence,
)
from n12_agent.telemetry import Telemetry, ToolUnavailable

ToolProgress = Callable[[int, str, str, dict[str, Any], ToolObservation | None], None]


# One question owns one evidence counter. Parallel probes may finish out of order.
@dataclass
class JetsonDeps:
    """Per-run dependency container holding telemetry source and recorded observations."""

    telemetry: Telemetry
    observations: list[ToolObservation] = field(default_factory=list)
    progress: ToolProgress | None = None
    _counter: int = field(default=0, init=False, repr=False, compare=False)
    _lock: threading.Lock = field(default_factory=threading.Lock, init=False, repr=False, compare=False)

    def next_evidence_id(self) -> str:
        """Return the next sequential evidence ID (E001, E002, ...)."""
        with self._lock:
            self._counter += 1
            return f"E{self._counter:03d}"

    def add_observation(self, observation: ToolObservation) -> None:
        """Append a ToolObservation under lock."""
        with self._lock:
            self.observations.append(observation)

    def sorted_observations(self) -> list[ToolObservation]:
        """Return recorded observations sorted by numeric evidence ID order."""
        def _sort_key(obs: ToolObservation) -> tuple[int, str]:
            eid = obs.evidence_id
            if eid.startswith("E") and eid[1:].isdigit():
                return (int(eid[1:]), eid)
            return (10**9, eid)

        with self._lock:
            return sorted(self.observations, key=_sort_key)


# Allocate the ID before probing so the UI can match each completion to its request.
def _record_tool_call(
    ctx: RunContext[JetsonDeps],
    tool_name: str,
    arguments: dict[str, Any],
    fn: Callable[[], dict[str, Any]],
) -> dict[str, Any]:
    """Execute a read-only telemetry tool, record a ToolObservation, and return its payload."""
    deps = ctx.deps
    evidence_id = deps.next_evidence_id()
    source = getattr(deps.telemetry, "source", "unknown")
    if deps.progress:
        # PydanticAI runs synchronous tools in AnyIO workers. Keep all terminal
        # output on the event-loop thread, including concurrent tool requests.
        from anyio.from_thread import run_sync
        run_sync(deps.progress, ctx.run_step, evidence_id, tool_name, arguments, None)
    # Preserve failed attempts in the trace, but never return invented readings.
    error = None
    try:
        data = fn()
    except (ToolUnavailable, OSError, ValueError) as exc:
        data = {}
        error = str(exc) if isinstance(exc, ToolUnavailable) else f"{type(exc).__name__}: {exc}"

    observation = ToolObservation(
        evidence_id=evidence_id,
        tool=tool_name,
        arguments=arguments,
        ok=error is None,
        source=source,
        data=data,
        error=error,
    )
    deps.add_observation(observation)
    if deps.progress:
        run_sync(deps.progress, ctx.run_step, evidence_id, tool_name, arguments, observation)
    return observation.model_dump(exclude_none=True)


PROMPTED_OUTPUT_TEMPLATE = (
    "Return ONLY a raw JSON object with keys status, action_code, evidence_ids, summary (no markdown)."
)


def _adapt_model_for_prompted_output(model: Any) -> Any:
    """Adapt TestModel instances configured with custom_output_args to emit raw JSON text."""
    if (
        isinstance(model, TestModel)
        and model.custom_output_args is not None
        and model.custom_output_text is None
    ):
        return TestModel(
            call_tools=model.call_tools,
            custom_output_text=json.dumps(model.custom_output_args, ensure_ascii=False),
            seed=model.seed,
        )
    return model


# Within-question reuse starts on turn two. Prefix reuse also covers the first turn.
def _cache_settings(mode: CacheMode, step: int):
    return {"temperature": 0.0, "max_tokens": 256, "extra_body": {
        "cache_prompt": mode == "prefix" or (mode == "within" and step > 1),
        "chat_template_kwargs": {"enable_thinking": False},
    }}


# Only subtract cache hits when every turn reports consistent token counts.
def _cache_record(mode, messages):
    if mode is None:
        return {}
    turns = [{"input": m.usage.input_tokens, "cached": m.usage.cache_read_tokens}
             for m in messages if isinstance(m, ModelResponse)]
    if not turns or any(t["input"] <= 0 or not 0 <= t["cached"] <= t["input"] for t in turns):
        return {"cache_mode": mode}
    cached = sum(t["cached"] for t in turns)
    return dict(cache_mode=mode, cache_turns=turns, cached_tokens=cached,
                prefill_tokens=sum(t["input"] for t in turns) - cached)


def create_agent(
    model: Any,
    model_name: str,
    profile: Profile,
    retries: int = 2,
    cache_mode: CacheMode | None = None,
) -> Agent[JetsonDeps, DiagnosisOutput]:
    """Build the PydanticAI diagnostic agent with 6 read-only tools and evidence validation."""
    system_prompt = build_system_prompt(profile, model_name)
    adapted_model = _adapt_model_for_prompted_output(model)
    agent: Agent[JetsonDeps, DiagnosisOutput] = Agent(
        model=adapted_model,
        model_settings=(lambda ctx: _cache_settings(cache_mode, ctx.run_step)) if cache_mode else None,
        deps_type=JetsonDeps,
        output_type=PromptedOutput(DiagnosisOutput, template=PROMPTED_OUTPUT_TEMPLATE),
        system_prompt=system_prompt,
        retries=retries,
    )

    # These six signatures and docstrings become the model-visible tool definitions.
    # The telemetry object chooses replay or live readings without changing the schema.
    @agent.tool
    def get_service_health(ctx: RunContext[JetsonDeps]) -> dict[str, Any]:
        """Check local HTTP service health endpoint responsiveness and latency."""
        return _record_tool_call(ctx, "get_service_health", {}, ctx.deps.telemetry.get_service_health)

    @agent.tool
    def get_process_memory_history(
        ctx: RunContext[JetsonDeps],
        samples: Annotated[int, Field(ge=3, le=10)] = 5,
    ) -> dict[str, Any]:
        """Sample target process RSS memory (KiB) over time to detect memory growth."""
        return _record_tool_call(
            ctx,
            "get_process_memory_history",
            {"samples": samples},
            lambda: ctx.deps.telemetry.get_process_memory_history(samples=samples),
        )

    @agent.tool
    def get_gpu_and_power(ctx: RunContext[JetsonDeps]) -> dict[str, Any]:
        """Read Jetson GPU load, frequency, INA3221 power rails, and power mode."""
        return _record_tool_call(ctx, "get_gpu_and_power", {}, ctx.deps.telemetry.get_gpu_and_power)

    @agent.tool
    def get_jetson_status(ctx: RunContext[JetsonDeps]) -> dict[str, Any]:
        """Read Jetson board load, available memory, disk usage, thermal zones, and fan RPM."""
        return _record_tool_call(ctx, "get_jetson_status", {}, ctx.deps.telemetry.get_jetson_status)

    @agent.tool
    def get_top_processes(
        ctx: RunContext[JetsonDeps],
        by: Literal["cpu", "rss"] = "cpu",
        limit: Annotated[int, Field(ge=1, le=10)] = 5,
    ) -> dict[str, Any]:
        """List top host processes sorted by CPU percentage or RSS memory."""
        return _record_tool_call(
            ctx,
            "get_top_processes",
            {"by": by, "limit": limit},
            lambda: ctx.deps.telemetry.get_top_processes(by=by, limit=limit),
        )

    @agent.tool
    def get_service_logs_tail(
        ctx: RunContext[JetsonDeps],
        lines: Annotated[int, Field(ge=1, le=100)] = 20,
    ) -> dict[str, Any]:
        """Read the tail of the service log file along with error and warning counts."""
        return _record_tool_call(
            ctx,
            "get_service_logs_tail",
            {"lines": lines},
            lambda: ctx.deps.telemetry.get_service_logs_tail(lines=lines),
        )

    # Reject citations to failed or unknown probes and let the model retry within its budget.
    @agent.output_validator
    def _validate_output(
        ctx: RunContext[JetsonDeps],
        output: DiagnosisOutput,
    ) -> DiagnosisOutput:
        observations = ctx.deps.sorted_observations()
        available_ids = {obs.evidence_id for obs in observations if obs.ok}
        try:
            validate_diagnosis_evidence(
                diagnosis=output,
                available_evidence_ids=available_ids,
                tool_calls=len(observations),
            )
        except ValueError as exc:
            raise ModelRetry(str(exc)) from exc
        return output

    return agent


# Use the same tool definitions for teacher trajectories and interactive diagnosis.
def export_openai_tools_schema(
    profile: Profile = "base",
    model_name: str = "Qwen3-1.7B",
) -> list[dict[str, Any]]:
    """Export the exact OpenAI wire tool schemas (strictly 6 read-only telemetry tools)."""
    model = OpenAIChatModel(
        model_name,
        provider=OpenAIProvider(base_url="http://127.0.0.1:8080/v1", api_key="local"),
    )
    agent = create_agent(model=model, model_name=model_name, profile=profile)
    function_tools = [tool.tool_def for tool in agent._function_toolset.tools.values()]
    output_schema = agent._output_schema
    output_toolset = getattr(output_schema, "toolset", None)
    output_tools = list(output_toolset.tool_defs) if output_toolset is not None else []

    request_params = ModelRequestParameters(
        function_tools=function_tools,
        output_mode=output_schema.mode,
        output_object=output_schema.object_def,
        output_tools=output_tools,
        prompted_output_template=output_schema.template,
        allow_text_output=output_schema.allows_text,
    )
    _, prepared = model.prepare_request(None, request_params)
    return [
        copy.deepcopy(dict(model._map_tool_definition(tool_def, {})))
        for tool_def in prepared.declared_tool_defs.values()
    ]


def _stringify_content(content: Any) -> str:
    if isinstance(content, str):
        return content
    try:
        return json.dumps(content, ensure_ascii=False)
    except TypeError:
        return str(content)


def _is_retry_part(part: Any) -> bool:
    if isinstance(part, RetryPromptPart):
        return True
    return getattr(part, "outcome", None) == "retried" or getattr(part, "retry", None) is not None


def _count_retries(messages: list[ModelMessage]) -> int:
    count = 0
    for message in messages:
        for part in message.parts:
            if _is_retry_part(part):
                count += 1
    return count


# Preserve call IDs and round boundaries so a replay can pair requests with results.
def _normalize_events(
    system_prompt: str,
    messages: list[ModelMessage],
    final_output: DiagnosisOutput | None = None,
) -> list[dict[str, Any]]:
    """Convert PydanticAI message history into normalized OpenAI-style chat events.

    Always starts with ``{"role": "system", "content": system_prompt}`` so downstream
    SFT export can cleanly swap ``events[0]`` between profiles. When ``final_output``
    is provided, the terminal assistant text message is canonicalized to raw JSON
    matching ``final_output.model_dump()``.
    """
    events: list[dict[str, Any]] = [{"role": "system", "content": system_prompt}]

    for message in messages:
        if isinstance(message, ModelRequest):
            for part in message.parts:
                if isinstance(part, SystemPromptPart):
                    continue
                if isinstance(part, UserPromptPart):
                    events.append({"role": "user", "content": _stringify_content(part.content)})
                elif isinstance(part, ToolReturnPart):
                    if getattr(part, "tool_kind", None) == "output":
                        continue
                    events.append(
                        {
                            "role": "tool",
                            "tool_call_id": part.tool_call_id,
                            "name": part.tool_name,
                            "content": _stringify_content(part.content),
                        }
                    )
                elif isinstance(part, RetryPromptPart):
                    if part.tool_name and part.tool_call_id:
                        events.append(
                            {
                                "role": "tool",
                                "tool_call_id": part.tool_call_id,
                                "name": part.tool_name,
                                "content": part.model_response(),
                            }
                        )
                    else:
                        events.append({"role": "user", "content": part.model_response()})
                elif isinstance(part, RetryFeedbackPart):
                    events.append({"role": "user", "content": part.model_response()})
        elif isinstance(message, ModelResponse):
            text_chunks: list[str] = []
            tool_calls: list[dict[str, Any]] = []

            for part in message.parts:
                if isinstance(part, TextPart):
                    if part.content:
                        text_chunks.append(part.content)
                elif isinstance(part, ToolCallPart):
                    try:
                        args_dict = part.args_as_dict(raise_if_invalid=True)
                        args_json = json.dumps(args_dict, ensure_ascii=False)
                    except (ValueError, AssertionError, TypeError):
                        try:
                            args_json = part.args_as_json_str()
                        except (ValueError, TypeError):
                            args_json = _stringify_content(part.args)
                    tool_calls.append(
                        {
                            "id": part.tool_call_id,
                            "type": "function",
                            "function": {
                                "name": part.tool_name,
                                "arguments": args_json,
                            },
                        }
                    )

            if tool_calls:
                events.append(
                    {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": tool_calls,
                    }
                )
            elif text_chunks:
                events.append({"role": "assistant", "content": "\n".join(text_chunks)})

    if final_output is not None:
        canonical_json = json.dumps(final_output.model_dump(), ensure_ascii=False)
        if events and events[-1].get("role") == "assistant" and not events[-1].get("tool_calls"):
            events[-1]["content"] = canonical_json
        else:
            events.append({"role": "assistant", "content": canonical_json})

    return events


DEFAULT_MAX_TOOL_CALLS = 6
DEFAULT_MAX_REQUESTS = 8


def run_diagnostic(
    question: str,
    model: Any,
    model_name: str,
    telemetry: Telemetry,
    profile: Profile = "prompt",
    case_id: str | None = None,
    backend: str = "local",
    max_retries: int = 2,
    group_id: str | None = None,
    max_tool_calls: int = DEFAULT_MAX_TOOL_CALLS,
    max_requests: int = DEFAULT_MAX_REQUESTS,
    cache_mode: CacheMode | None = None,
    progress: ToolProgress | None = None,
) -> RunRecord:
    """Execute one diagnostic run and return a complete RunRecord."""
    system_prompt = build_system_prompt(profile, model_name)
    system_prompt_sha256 = hashlib.sha256(system_prompt.encode("utf-8")).hexdigest()
    if cache_mode is not None and backend != "local":
        raise ValueError("KV cache controls require local llama-server")
    agent = create_agent(
        cache_mode=cache_mode,
        model=model,
        model_name=model_name,
        profile=profile,
        retries=max_retries,
    )
    deps = JetsonDeps(telemetry=telemetry, progress=progress)
    run_id = f"run-{uuid.uuid4().hex[:12]}"
    telemetry_source = getattr(telemetry, "source", "unknown")

    # Bound both tool executions and model requests: an invalid reply can consume a turn without a probe.
    usage_limits = UsageLimits(
        tool_calls_limit=max_tool_calls,
        request_limit=max_requests,
    )
    started = time.perf_counter()
    captured: list[ModelMessage] = []
    failure = None
    try:
        with capture_run_messages() as captured:
            result = agent.run_sync(question, deps=deps, usage_limits=usage_limits)
    except Exception as exc:
        elapsed_ms = round((time.perf_counter() - started) * 1000.0, 2)
        # A failed turn has no result object. Keep completed probes and partial usage.
        messages = captured
        failure = {"type": type(exc).__name__, "message": str(exc)}
        diagnosis = None
        usage = [m.usage for m in messages if isinstance(m, ModelResponse)]
        inputs = [u.input_tokens for u in usage if u.input_tokens is not None]
        outputs = [u.output_tokens for u in usage if u.output_tokens is not None]
        prompt_tokens = sum(inputs) if inputs else None
        completion_tokens = sum(outputs) if outputs else None
    else:
        elapsed_ms = round((time.perf_counter() - started) * 1000.0, 2)
        messages = result.all_messages()
        diagnosis = result.output
        prompt_tokens = result.usage.input_tokens
        completion_tokens = result.usage.output_tokens

    # An unresolved diagnosis is a valid reply; a failed run has no diagnosis.
    observations = deps.sorted_observations()
    outcome: Outcome
    if diagnosis is None:
        outcome = "failed"
    elif not observations and diagnosis.status == "info":
        outcome = "replied"
    elif diagnosis.status == "unresolved":
        outcome = "unresolved"
    else:
        outcome = "answered"

    # Keep the question even if the backend failed before sending a request.
    events = _normalize_events(system_prompt, messages, final_output=diagnosis)
    if not messages and failure:
        events.append({"role": "user", "content": question})
    path = [obs.model_dump(include={"evidence_id", "tool", "arguments", "ok"}) for obs in observations]

    return RunRecord(
        run_id=run_id,
        case_id=case_id,
        group_id=group_id,
        profile=profile,
        backend=backend,
        model=model_name,
        telemetry_source=telemetry_source,
        system_prompt_sha256=system_prompt_sha256,
        question=question,
        elapsed_ms=elapsed_ms,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        tool_calls=len(observations),
        retries=_count_retries(messages),
        outcome=outcome,
        path=path,
        diagnosis=diagnosis,
        failure=failure,
        observations=observations,
        events=events,
        **_cache_record(cache_mode, messages),
    )
