"""CLI help for capability questions. This is not a model evaluation."""

import hashlib
import re
import uuid

from n12_agent.schemas import TOOL_NAMES, DiagnosisOutput, RunRecord

# Each entry pairs display text with the optional CLI setting required for live readings.
_TOOLS = {
    "get_service_health": ("HTTP health and latency", "服务健康和延迟", "health_port"),
    "get_process_memory_history": ("process RSS trend", "进程内存趋势", "pid"),
    "get_gpu_and_power": ("GPU load and power", "GPU 负载和功耗", None),
    "get_jetson_status": ("RAM, disk, temperature, fan", "内存、磁盘、温度和风扇", None),
    "get_top_processes": ("top CPU/RSS processes", "高占用进程", None),
    "get_service_logs_tail": ("recent service logs", "服务日志", "log_path"),
}


# Match whole questions to avoid intercepting diagnostic requests that mention tools.
def capability_answer(question, args):
    text = " ".join(question.casefold().strip(" \n\t?!.,。？！").split())
    zh = re.fullmatch(r"(?:请问|请)?(?:你|你们)?(?:现在|目前|一共)?(?:有多少个?工具|有几个工具|"
                      r"有哪些工具|能做什么|可以做什么|能用哪些工具|支持哪些工具|列出(?:你的)?工具)", text)
    if not zh and not re.fullmatch(
        r"(?:please )?(?:how many (?:diagnostic )?tools (?:do you have|can you use|are (?:there|available))"
        r"|(?:what|which) tools (?:do you have|can you use|are available|do you support)"
        r"|(?:show|list)(?: me)? (?:all )?(?:your |the |available )?tools"
        r"|what can you do|what are your (?:tools|capabilities)|tools|/tools)", text
    ):
        return None
    zh = zh and not args.chat
    n = len(TOOL_NAMES)
    lines = [f"我有 {n} 个只读诊断工具：" if zh else f"I have {n} read-only diagnostic tools:"]
    for tool in TOOL_NAMES:
        en, cn, arg = _TOOLS[tool]
        detail = cn if zh else en
        if args.telemetry == "jetson" and arg and getattr(args, arg) is None:
            detail += (" · 需要 " if zh else " · needs ") + "--" + arg.replace("_", "-")
        lines.append(f"{tool}  ·  {detail}")
    if args.telemetry == "replay":
        lines.append("当前使用模拟数据。" if zh else "Using simulated telemetry.")
    return "\n".join(lines)


# Mark local help as built-in so logs cannot mistake it for a model response.
def catalog_record(args, telemetry, answer):
    return RunRecord(
        run_id="help-" + uuid.uuid4().hex[:12], case_id=args.case_id,
        profile=args.profile, backend="builtin", model="tool-catalog",
        telemetry_source=telemetry.source, question=args.question,
        system_prompt_sha256=hashlib.sha256(b"").hexdigest(), elapsed_ms=0, outcome="replied",
        diagnosis=DiagnosisOutput(status="info", action_code="none", summary=answer),
    )
