"""Tests for the n12_agent CLI (__main__.py)."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from pydantic_ai.messages import ModelResponse, TextPart, ToolCallPart
from pydantic_ai.models.function import FunctionModel


_JETSON_ROOT = Path(__file__).resolve().parent.parent


def _run_cli(args: list[str], stdin_text: str | None = None) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "n12_agent", *args],
        input=stdin_text,
        capture_output=True,
        text=True,
        check=False,
        cwd=_JETSON_ROOT,
    )


def test_cli_single_run_with_test_backend():
    proc = _run_cli(
        [
            "Check service health.",
            "--backend",
            "test",
            "--telemetry",
            "replay",
            "--scenario",
            "healthy",
            "--profile",
            "base",
        ]
    )
    assert proc.returncode == 0, proc.stderr
    data = json.loads(proc.stdout)
    assert data["profile"] == "base"
    assert data["backend"] == "test"
    assert data["outcome"] == "answered"
    assert "elapsed_ms" in data


def test_cli_pretty_trace_and_log_append(tmp_path: Path):
    log_file = tmp_path / "logs" / "runs.jsonl"
    proc1 = _run_cli(
        [
            "Is process memory still growing?",
            "--backend",
            "test",
            "--telemetry",
            "replay",
            "--scenario",
            "memory_growth",
            "--profile",
            "lora",
            "--case-id",
            "cli-001",
            "--pretty",
            "--trace",
            "--log",
            str(log_file),
        ]
    )
    assert proc1.returncode == 0, proc1.stderr
    assert "cli-001" in proc1.stdout or "memory_growth" in proc1.stdout
    assert "E001" in proc1.stdout

    proc2 = _run_cli(
        [
            "What is a read-only diagnostic agent?",
            "--backend",
            "test",
            "--telemetry",
            "replay",
            "--scenario",
            "info",
            "--profile",
            "prompt",
            "--case-id",
            "cli-002",
            "--trace",
            "--log",
            str(log_file),
        ]
    )
    assert proc2.returncode == 0, proc2.stderr
    parsed2 = json.loads(proc2.stdout)
    assert parsed2["outcome"] == "replied"
    assert parsed2["tool_calls"] == 0
    assert "E001" not in proc2.stderr

    lines = log_file.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2
    rec1 = json.loads(lines[0])
    rec2 = json.loads(lines[1])
    assert rec1["case_id"] == "cli-001"
    assert rec1["profile"] == "lora"
    assert rec2["case_id"] == "cli-002"
    assert rec2["outcome"] == "replied"


def test_cli_chat_mode(tmp_path: Path):
    log_file = tmp_path / "chat.jsonl"
    proc = _run_cli(
        [
            "--chat",
            "--backend",
            "test",
            "--telemetry",
            "replay",
            "--scenario",
            "healthy",
            "--profile",
            "base",
            "--log",
            str(log_file),
        ],
        stdin_text="Check service health.\n\nquit\n",
    )
    assert proc.returncode == 0, proc.stderr
    assert "healthy" in proc.stdout
    lines = log_file.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1
    assert json.loads(lines[0])["question"] == "Check service health."


def test_chat_initial_question_replay_and_commands(tmp_path):
    log = tmp_path / "turns.jsonl"
    proc = _run_cli(["--chat", "--backend", "test", "--case-id", "demo",
                     "--log", str(log), "Check service health."],
                    "/last\n/tools\n/trace on\n/again\n/clear\n/quit\n")
    assert proc.returncode == 0, proc.stderr
    turns = [json.loads(s) for s in log.read_text().splitlines()]
    assert [t["case_id"] for t in turns] == ["demo-1", "demo-2"]
    assert turns[0]["run_id"] != turns[1]["run_id"]
    assert turns[0]["question"] == turns[1]["question"] == "Check service health."
    assert "http_status" in proc.stdout and "\x1b" not in proc.stdout


def test_tool_questions_are_local_and_distinguish_missing_targets(monkeypatch, capsys):
    from n12_agent import __main__ as cli
    from n12_agent.schemas import TOOL_NAMES
    monkeypatch.setattr(cli, "build_model", lambda **kw: (_ for _ in ()).throw(AssertionError()))
    for question in ("how many tools do you have?", "你有几个工具？", "what can you do"):
        assert cli.main([question, "--telemetry", "jetson", "--pid", "1"]) == 0
        record = json.loads(capsys.readouterr().out)
        assert record["backend"] == "builtin" and record["tool_calls"] == 0
        text = record["diagnosis"]["summary"]
        assert all(tool in text for tool in TOOL_NAMES)
        assert "--health-port" in text and "--log-path" in text and "--pid" not in text


def test_chat_preserves_real_diagnostic_requests_and_rejects_typos():
    proc = _run_cli(["--backend", "test", "--chat"],
                    "/modle 2\nHow many tools do you have and check service health?\n/q\n")
    assert proc.returncode == 1 and "/help" in proc.stderr
    assert proc.stdout.count("healthy") >= 1 and "I have 6" not in proc.stdout


def test_live_tool_chain_groups_calls_and_replays_without_rerunning(monkeypatch, capsys):
    import io
    from n12_agent import __main__ as cli

    calls = []

    def model(messages, info):
        calls.append(len(messages))
        if len(calls) == 1:
            return ModelResponse(parts=[ToolCallPart("get_gpu_and_power", {}),
                                        ToolCallPart("get_service_health", {})])
        if len(calls) == 2:
            return ModelResponse(parts=[ToolCallPart("get_top_processes", {"limit": 2})])
        return ModelResponse(parts=[TextPart(json.dumps({
            "status": "healthy", "action_code": "none", "summary": "Service is healthy.",
            "evidence_ids": ["E001", "E002", "E003"],
        }))])

    monkeypatch.setattr(cli, "build_model", lambda **kw: (FunctionModel(model), "fake"))
    monkeypatch.setattr(sys, "stdin", io.StringIO("Check the board.\n/chain\n/q\n"))
    assert cli.main(["--chat", "--backend", "test"]) == 0
    text = capsys.readouterr().out
    assert len(calls) == 3
    assert text.count("Round 1") == text.count("Round 2") == 2
    assert text.index("get_service_health") < text.index("Round 2") < text.index("limit=2")
    assert text.index("GPU 16.0%") < text.index("Service is healthy.")
    assert "HTTP 200" in text


def test_hidden_chain_still_available_on_request():
    proc = _run_cli(["--backend", "test", "--chat", "--no-trace"], "Check.\n/chain\n/q\n")
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.count("get_service_health()") == 1
    assert proc.stdout.index("/chain") < proc.stdout.index("HTTP 200")


def test_cli_rejects_ignored_or_invalid_options_before_startup():
    import pytest
    from n12_agent.__main__ import main
    for bad in (["--health-port", "0"], ["--pid", "-3"], ["--model-port", "65536"],
                ["--plain"], ["--distill-output", "unused"],
                ["--distill-input", "ignored", "--distill-output", "out", "--chat"]):
        with pytest.raises(SystemExit) as exc:
            main(bad)
        assert exc.value.code == 2


def test_missing_deepseek_key_exits_one():
    # Missing DEEPSEEK_API_KEY
    proc_key = subprocess.run(
        [sys.executable, "-m", "n12_agent", "Check service health.", "--backend", "deepseek"],
        capture_output=True,
        text=True,
        check=False,
        cwd=_JETSON_ROOT,
        env={"PATH": "/usr/bin:/bin", "N12_DISABLE_DOTENV": "1"},
    )
    assert proc_key.returncode == 1
    assert "DEEPSEEK_API_KEY" in proc_key.stderr

def test_cli_failed_run_exits_one_and_jetson_test_exits_zero(tmp_path: Path, monkeypatch):
    from n12_agent import __main__ as cli_main
    from n12_agent.schemas import RunRecord

    log_file = tmp_path / "failed.jsonl"

    def fake_failed_run(**kwargs) -> RunRecord:
        return RunRecord(
            run_id="run-fail",
            case_id=kwargs.get("case_id"),
            profile=kwargs["profile"],
            backend=kwargs["backend"],
            model=kwargs["model_name"],
            telemetry_source="synthetic_replay",
            system_prompt_sha256="abc",
            question=kwargs["question"],
            elapsed_ms=10.0,
            outcome="failed",
            failure={"type": "RuntimeError", "message": "connection refused"},
        )

    monkeypatch.setattr(cli_main, "run_diagnostic", fake_failed_run)
    exit_code = cli_main.main(
        [
            "Check service health.",
            "--backend",
            "test",
            "--case-id",
            "fail-001",
            "--log",
            str(log_file),
        ]
    )
    assert exit_code == 1
    logged = json.loads(log_file.read_text(encoding="utf-8").strip())
    assert logged["outcome"] == "failed"
    assert logged["case_id"] == "fail-001"

    proc_jetson = _run_cli(
        [
            "Check Jetson status.",
            "--backend",
            "test",
            "--telemetry",
            "jetson",
            "--profile",
            "base",
        ]
    )
    assert proc_jetson.returncode == 0, proc_jetson.stderr
    jetson_data = json.loads(proc_jetson.stdout)
    assert jetson_data["outcome"] == "unresolved"
    assert jetson_data["telemetry_source"] == "jetson_live"

