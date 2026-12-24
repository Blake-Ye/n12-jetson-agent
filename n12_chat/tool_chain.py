"""Present executed telemetry calls, grouped by the model step that requested them."""

import json


# Keep the live line compact. The full observation remains available through /last.
def readings(obs):
    data = obs.data
    values = []
    for key, label, unit in (
        ("state", "", ""), ("http_status", "HTTP ", ""), ("latency_ms", "", " ms"),
        ("reason", "", ""), ("gpu_load_percent", "GPU ", "%"), ("gpu_freq_mhz", "", " MHz"),
        ("total_power_mw", "", " mW"), ("load_1m", "Load ", ""),
        ("mem_available_kib", "Available ", " KiB"), ("disk_used_percent", "Disk ", "%"),
        ("fan_rpm", "Fan ", " RPM"), ("line_count", "", " lines"),
        ("error_count", "Errors ", ""), ("warn_count", "Warnings ", ""),
    ):
        if data.get(key) is not None:
            values.append(f"{label}{data[key]}{unit}")
    for zone, temp in (data.get("temperatures_c") or {}).items():
        if temp is not None:
            values.append(f"{zone.removesuffix('-thermal')} {temp}°C")
    rss = data.get("rss_kib")
    if rss:
        values.append(f"RSS {rss[0]} → {rss[-1]} KiB")
    for proc in (data.get("processes") or [])[:2]:
        value = f"{proc.get('rss_kib')} KiB" if data.get("by") == "rss" else f"{proc.get('cpu_percent')}%"
        values.append(f"{proc.get('comm')} {value}")
    return " · ".join(values) or "See /last"


class ToolChain:
    def __init__(self, ui, title, visible):
        self.ui = ui
        self.title = title
        self.visible = visible
        self.steps = {}
        self.pending = set()

    # One model step may launch several probes. Match starts and finishes by evidence ID.
    def __call__(self, step, eid, tool, arguments, observation):
        if step not in self.steps:
            self.steps[step] = []
            if self.visible:
                self.ui.write("user", f"Tool chain  ·  Round {len(self.steps)}")
        if observation is None:
            args = ", ".join(f"{k}={json.dumps(v, ensure_ascii=False)}" for k, v in arguments.items())
            line = ("", f"  ↳ {eid}  {tool}({args})")
            self.pending.add(eid)
        else:
            self.pending.discard(eid)
            line = (("answer", f"  ✓ {eid}  {readings(observation)}") if observation.ok else
                    ("error", f"  ✗ {eid}  {tool}: {observation.error}"))
        self.steps[step].append(line)
        if self.visible:
            self.ui.write(*line)
            busy = f"Running  {' · '.join(sorted(self.pending))}" if self.pending else "Waiting for model…"
            self.ui.draw(self.title, busy=busy)

    # Show the original order of events without touching the sensors again.
    def replay(self, ui):
        for i, lines in enumerate(self.steps.values(), 1):
            ui.write("user", f"Tool chain  ·  Round {i}")
            for line in lines:
                ui.write(*line)
