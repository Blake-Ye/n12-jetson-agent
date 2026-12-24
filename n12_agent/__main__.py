"""CLI entry point for the N12 Jetson PydanticAI diagnostic agent."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Sequence

# Disable the PydanticAI welcome banner before importing pydantic_ai modules so
# stdout remains valid machine-readable JSON when --pretty is not set.
os.environ.setdefault("PYDANTIC_AI_NO_BANNER", "1")

from n12_agent.agent import run_diagnostic  # noqa: E402
from n12_agent.backends import BackendKind, build_model, configure_test_model  # noqa: E402
from n12_chat.tool_catalog import capability_answer, catalog_record  # noqa: E402
from n12_agent.prompts import PROFILES  # noqa: E402
from n12_agent.schemas import SCENARIOS, RunRecord  # noqa: E402
from n12_agent.telemetry import JetsonTelemetry, ReplayTelemetry, Telemetry  # noqa: E402

DEFAULT_QUESTION = "Check current service health, resource usage, and Jetson system status."

def build_parser() -> argparse.ArgumentParser:
    """Create the argument parser for ``python -m n12_agent``."""
    parser = argparse.ArgumentParser(
        prog="python -m n12_agent",
        description="N12 Jetson read-only PydanticAI diagnostic agent and chat CLI.",
    )
    parser.add_argument(
        "question",
        nargs="?",
        default=None,
        help="Diagnostic question, or first question with --chat.",
    )
    parser.add_argument(
        "--backend",
        choices=("local", "deepseek", "test"),
        default="local",
        help="Model backend: local llama-server, deepseek API, or offline test.",
    )
    parser.add_argument(
        "--profile",
        choices=PROFILES,
        default="base",
        help="Controlled system prompt profile (base, prompt, grounded, grounded_short, or lora).",
    )
    parser.add_argument(
        "--telemetry",
        choices=("replay", "jetson"),
        default="replay",
        help="Telemetry source: synthetic replay or live Jetson probes.",
    )
    parser.add_argument(
        "--scenario",
        choices=SCENARIOS,
        default="healthy",
        help="Synthetic replay scenario when --telemetry=replay.",
    )
    parser.add_argument("--cache-mode", choices=("off", "within", "prefix"),
                        help="Local llama-server KV reuse. Omit to keep server defaults.")
    parser.add_argument("--model", default=None, help="Override model name/alias.")
    parser.add_argument(
        "--model-port",
        type=int,
        default=8080,
        help="Port for local llama-server when --backend=local.",
    )
    parser.add_argument("--api-key", default=None, help="Explicit API key override.")
    parser.add_argument("--base-url", default=None, help="Explicit OpenAI-compatible base URL.")
    parser.add_argument("--pid", type=int, default=None, help="Target application PID.")
    parser.add_argument(
        "--health-port",
        type=int,
        default=None,
        help="Local HTTP health-check port for live Jetson telemetry.",
    )
    parser.add_argument(
        "--health-path",
        default="/health",
        help="Local HTTP health-check path (default: /health).",
    )
    parser.add_argument(
        "--log-path",
        type=Path,
        default=None,
        help="Target service log file path for get_service_logs_tail.",
    )
    parser.add_argument("--case-id", default=None, help="Optional case identifier for logs.")
    parser.add_argument(
        "--chat",
        action="store_true",
        help="Start a diagnostic chat window. Type /help for commands.",
    )
    parser.add_argument("--plain", action="store_true", help="Use line mode with --chat.")
    parser.add_argument(
        "--pretty",
        action="store_true",
        help="Print a human-readable summary/trace instead of raw JSON.",
    )
    parser.add_argument(
        "--log",
        type=Path,
        default=None,
        help="Append each RunRecord as JSONL to this path.",
    )
    parser.add_argument(
        "--trace",
        action=argparse.BooleanOptionalAction,
        help="Show calls (default on in chat; stderr in JSON mode).",
    )
    return parser


# Select the data source separately from the model that decides which tools to call.
def _build_telemetry(args: argparse.Namespace) -> Telemetry:
    if args.telemetry == "replay":
        return ReplayTelemetry(scenario=args.scenario)
    return JetsonTelemetry(
        pid=args.pid,
        health_port=args.health_port,
        health_path=args.health_path,
        log_path=args.log_path,
    )


def _append_log(log_path: Path | None, record: RunRecord) -> None:
    if log_path is None:
        return
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as fh:
        fh.write(record.model_dump_json() + "\n")


def _format_trace_lines(record: RunRecord) -> list[str]:
    lines: list[str] = []
    for obs in record.observations:
        status_tag = "ok" if obs.ok else f"error={obs.error}"
        args_str = json.dumps(obs.arguments, ensure_ascii=False)
        lines.append(f"  - [{obs.evidence_id}] {obs.tool}({args_str}) -> {status_tag}")
    return lines


def _format_pretty(record: RunRecord, include_trace: bool) -> str:
    header_parts = [
        f"run_id={record.run_id}",
        f"outcome={record.outcome}",
        f"backend={record.backend}",
        f"model={record.model}",
        f"profile={record.profile}",
        f"elapsed_ms={record.elapsed_ms:.2f}",
        f"tool_calls={record.tool_calls}",
        f"retries={record.retries}",
    ]
    if record.case_id:
        header_parts.insert(1, f"case_id={record.case_id}")
    lines = [" | ".join(header_parts)]

    if record.diagnosis is not None:
        diag = record.diagnosis
        ev = ", ".join(diag.evidence_ids) if diag.evidence_ids else "none"
        lines.append(f"diagnosis: status={diag.status} action_code={diag.action_code} evidence=[{ev}]")
        lines.append(f"summary: {diag.summary}")
    elif record.failure is not None:
        lines.append(f"failure: {record.failure}")

    if include_trace and record.observations:
        lines.append("trace:")
        lines.extend(_format_trace_lines(record))
    return "\n".join(lines)


def _emit_run_output(record: RunRecord, pretty: bool, trace: bool) -> None:
    if pretty:
        print(_format_pretty(record, include_trace=trace))
        return
    print(json.dumps(record.model_dump(mode="json"), ensure_ascii=False, indent=2))
    if trace and record.observations:
        trace_text = "\n".join(_format_trace_lines(record))
        print(f"trace:\n{trace_text}", file=sys.stderr)


def _exit_code_for_record(record: RunRecord) -> int:
    return 0 if record.outcome in ("answered", "replied", "unresolved") else 1


# Keep logging, presentation and exit status consistent for one-shot requests.
def _finish(args, record):
    _emit_run_output(record, pretty=args.pretty, trace=args.trace)
    try:
        _append_log(args.log, record)
    except OSError as exc:
        print(f"Cannot write --log: {exc}", file=sys.stderr)
        return 1
    return _exit_code_for_record(record)


def main(argv: Sequence[str] | None = None, *, controller=None) -> int:
    """CLI entry point returning process exit code."""
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.plain and not args.chat:
        parser.error("--plain requires --chat")
    for flag, port in (("--model-port", args.model_port), ("--health-port", args.health_port)):
        if port is not None and not 1 <= port <= 65535:
            parser.error(f"{flag} must be in 1..65535")
    if args.pid is not None and args.pid <= 0:
        parser.error("--pid must be positive")
    if args.question is not None and not args.question.strip():
        parser.error("question must not be empty")
    if args.cache_mode and args.backend != "local":
        parser.error("--cache-mode requires --backend local")

    # Answer catalog questions from local definitions before opening a model connection.
    if not args.chat and args.question:
        answer = capability_answer(args.question, args)
        if answer:
            return _finish(args, catalog_record(args, _build_telemetry(args), answer))
    try:
        backend: BackendKind = args.backend
        model, resolved_model = build_model(
            backend=backend,
            model_name=args.model,
            local_port=args.model_port,
            api_key=args.api_key,
            base_url=args.base_url,
        )
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    configure_test_model(model, args.telemetry, args.scenario)

    telemetry = _build_telemetry(args)

    # Interactive and one-shot requests share the same diagnostic function.
    if args.chat:
        from n12_chat.chat_session import chat
        return chat(args, model, resolved_model, telemetry, run_diagnostic, _append_log, controller)

    question = args.question if args.question is not None else DEFAULT_QUESTION

    record = run_diagnostic(
        question=question,
        model=model,
        model_name=resolved_model,
        telemetry=telemetry,
        profile=args.profile,
        case_id=args.case_id,
        cache_mode=args.cache_mode,
        backend=args.backend,
    )
    return _finish(args, record)


if __name__ == "__main__":
    raise SystemExit(main())
