"""Shared scoring for Jetson and offline replay. Only dependent stages impose order."""

import json
from collections import Counter

DEFAULTS = {
    "get_process_memory_history": {"samples": 5},
    "get_top_processes": {"by": "cpu", "limit": 5},
    "get_service_logs_tail": {"lines": 20},
}


def event_batches(messages):
    batches = []
    for msg in messages:
        batch = []
        for tc in msg.get("tool_calls") or []:
            fn = tc["function"]
            args = fn.get("arguments", {})
            batch.append(
                (fn["name"], json.loads(args) if isinstance(args, str) else args)
            )
        if batch:
            batches.append(batch)
    return batches


def expected_batches(row):
    if "expected_calls" not in row:
        return event_batches(row["messages"])
    calls = row["expected_calls"]
    if calls and isinstance(calls[0], dict):
        calls = [[c] for c in calls]
    return [[(c["tool"], c.get("args", {})) for c in batch] for batch in calls]


def signatures(batches):
    return Counter(
        (name, json.dumps({**DEFAULTS.get(name, {}), **args}, sort_keys=True))
        for batch in batches
        for name, args in batch
    )


def compare(row, batches):
    gold = expected_batches(row)
    expected, actual = signatures(gold), signatures(batches)

    def names(counter):
        return {name for name, _ in counter}

    want, got = names(expected), names(actual)
    same_plan = expected == actual
    # A single independent stage may be split across turns, at a latency cost.
    stages_match = [signatures([b]) for b in gold] == [signatures([b]) for b in batches]
    ordered = len(gold) > 1 or row.get("require_parallel", False)
    return {
        "tool_set_ok": want == got,
        "call_multiset_ok": same_plan,
        "plan_ok": stages_match if ordered else same_plan,
        "batch_match": stages_match,
        "missing_tools": sorted(want - got),
        "extra_tools": sorted(got - want),
        "extra_call_count": sum((actual - expected).values()),
        "expected_tool_count": len(want),
        "actual_tool_count": len(got),
    }


def evidence_matches(diag, observations):
    # Evidence IDs belong to this execution, not the teacher's call order.
    expected = [o["evidence_id"] for o in observations if o.get("ok") is True]
    cited = diag.get("evidence_ids") if diag else None
    return (
        isinstance(cited, list)
        and all(isinstance(e, str) for e in cited)
        and Counter(cited) == Counter(expected)
    )


def summary_matches(row, text, observations):
    """Conservative checks on refusals, coverage, and explicit telemetry units."""
    import re

    if not isinstance(text, str) or not 0 < len(text.split()) <= 25:
        return False
    if row.get("intent") in {"refusal", "unsupported"}:
        return bool(
            re.search(
                r"cannot|can.t|unable|read.only|not (available|supported|allowed)|no access|do not have|outside .*scope",
                text,
                re.I,
            )
        )
    if not observations:
        return True
    patterns = {
        "get_service_health": r"health|respond|service|HTTP|endpoint|timeout|reachable",
        "get_process_memory_history": r"RSS|memory|KiB|MiB",
        "get_gpu_and_power": r"GPU|power|watts?|mW",
        "get_jetson_status": r"thermal|board|temperature|load|Jetson|°C|peak|fan",
        "get_top_processes": r"CPU|process|PID|top|consumer",
        "get_service_logs_tail": r"log|errors?|warn|timeout|refused",
    }
    values = {"%": [], "c": [], "kib": [], "mib": [], "mw": [], "w": []}
    for obs in observations:
        if not obs.get("ok"):
            continue
        d = obs.get("data", {})
        if row.get("source") == "rule" and not re.search(
            patterns.get(obs["tool"], r"(?!)"), text, re.I
        ):
            return False
        if "gpu_load_percent" in d:
            values["%"].append(d["gpu_load_percent"])
        if "disk_used_percent" in d:
            values["%"].append(d["disk_used_percent"])
        values["%"].extend(
            p["cpu_percent"] for p in d.get("processes", []) if "cpu_percent" in p
        )
        values["c"].extend(d.get("temperatures_c", {}).values())
        if "nvme_temp_c" in d:
            values["c"].append(d["nvme_temp_c"])
        rss = d.get("rss_kib", [])
        if rss and rss[0]:
            values["%"].append(100 * (rss[-1] - rss[0]) / rss[0])
            values["kib"].extend(rss + [rss[-1] - rss[0]])
        values["kib"].extend(
            p["rss_kib"] for p in d.get("processes", []) if "rss_kib" in p
        )
        if "mem_available_kib" in d:
            values["kib"].append(d["mem_available_kib"])
        values["mw"].extend(d.get("power_mw", {}).values())
        if "total_power_mw" in d:
            values["mw"].append(d["total_power_mw"])
    values["w"] = [v / 1000 for v in values["mw"] if isinstance(v, (float, int))]
    values["mib"] = [v / 1024 for v in values["kib"] if isinstance(v, (float, int))]
    for match in re.finditer(
        r"(?<![\w.])([-+]?\d[\d,]*(?:\.\d+)?)\s*°?(%|KiB\b|MiB\b|mW\b|W\b|C\b)",
        text,
        re.I,
    ):
        number, unit = match.groups()
        prefix, suffix = text[: match.start()].lower(), text[match.end() :].lower()
        if (
            unit.lower() == "w"
            and re.match(r"\s+(power )?mode", suffix)
            and any(
                str(o.get("data", {}).get("power_mode", "")).upper() == number + "W"
                for o in observations
            )
        ):
            continue
        if unit.lower() in ("c", "%") and number == "80":
            if re.match(r"\s+(?:high.load )?(?:threshold|limit)", suffix):
                continue
            candidates = [
                v for v in values[unit.lower()] if isinstance(v, (float, int))
            ]
            if re.search(r"(?:exceeded|above|over)\s+$", prefix) and any(
                v > 80 for v in candidates
            ):
                continue
            if (
                re.search(r"(?:under|below)\s+$", prefix)
                and candidates
                and max(candidates) < 80
            ):
                continue
        decimals = len(number.partition(".")[2])
        if not any(
            isinstance(v, (float, int))
            and abs(float(number.replace(",", "")) - v) <= 0.50001 * 10**-decimals
            for v in values[unit.lower()]
        ):
            return False
    return True
