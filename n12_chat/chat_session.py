"""Interactive diagnosis. Only explicit operator commands can change models."""

from __future__ import annotations

import json
import os
import sys

from n12_chat.tool_catalog import capability_answer
from n12_agent.prompts import PROFILES
from n12_chat.tool_chain import ToolChain


class Plain:
    def write(self, tag, text):
        print(text, file=sys.stderr if tag == "error" else sys.stdout, flush=True)

    def clear(self):
        pass

    def read(self, title):
        return input("n12> " if sys.stdin.isatty() else "")

    def draw(self, title, busy):
        if sys.stdin.isatty():
            print(busy, flush=True)

    def choose_model(self, controller):
        self.write("", controller.listing())
        if not (sys.stdin.isatty() and sys.stdout.isatty()):
            return None
        key = input("Model number or name (Enter to cancel) › ").strip()
        return None if key.lower() in ("", "q", "quit", "/quit") else key


# Use the full screen only on a capable terminal. Pipes and scripts need plain text.
def with_ui(plain, run_ui):
    if not plain and sys.stdin.isatty() and sys.stdout.isatty() and os.getenv("TERM", "") not in ("", "dumb"):
        try:
            import curses
            from n12_chat.terminal_window import Window
        except ImportError:
            pass
        else:
            try:
                curses.setupterm()
            except curses.error:
                pass
            else:
                return curses.wrapper(lambda screen: run_ui(Window(screen)))
    return run_ui(Plain())


def chat(args, model, name, telemetry, run, append, controller=None):
    return with_ui(args.plain, lambda ui: session(
        ui, args, model, name, telemetry, run, append, controller))


# Render the final answer separately from the live trace so hiding calls never hides errors.
def show(ui, record, trace):
    if trace and not record.observations:
        ui.write("info", "No telemetry tools ran.")
    diag = record.diagnosis
    if diag:
        ui.write("answer" if diag.status in ("healthy", "info") else "warning",
                 f"N12  ·  {diag.status}")
        ui.write("", diag.summary)
        if diag.action_code != "none":
            ui.write("", "Action  " + diag.action_code)
    else:
        error = record.failure
        if isinstance(error, dict):
            error = f"{error.get('type', 'Error')}: {error.get('message', '')}"
        ui.write("error", f"Diagnosis failed  {error}")
        if record.backend == "local":
            ui.write("info", "Check /status and the model server port. Retry with /again.")
    if not trace:
        for obs in record.observations:
            if not obs.ok:
                ui.write("error", f"  ✗ {obs.evidence_id}  {obs.tool}: {obs.error}")
    stats = f"{record.elapsed_ms/1000:.2f} s  ·  Tools: {record.tool_calls}"
    if diag and diag.evidence_ids:
        stats += "  ·  " + ", ".join(diag.evidence_ids)
    if record.retries:
        stats += f"  ·  Retries: {record.retries}"
    ui.write("info", stats)


def session(ui, args, model, name, telemetry, run, append, controller):
    turn, last, failed = 0, None, False
    source = "LIVE" if args.telemetry == "jetson" else "REPLAY:" + args.scenario
    pending = args.question
    trace = args.trace is not False

    def title():
        label = controller.label if controller else name
        return f"{label}  ·  {source}  ·  {args.profile}  ·  {args.backend}"

    # Report missing probe targets before the user tries a service-specific question.
    def status():
        ui.write("info", title())
        if args.backend == "local":
            endpoint = "custom URL" if args.base_url else f"127.0.0.1:{args.model_port}"
            ui.write("", f"{endpoint}  ·  KV {args.cache_mode or 'default'}  ·  trace {'on' if trace else 'off'}")
        if args.telemetry == "jetson":
            ui.write("", f"Health port {args.health_port or '—'}   PID {args.pid or '—'}   Log {args.log_path or '—'}")
            missing = [flag for flag, v in (("--health-port", args.health_port), ("--pid", args.pid),
                                           ("--log-path", args.log_path)) if v is None]
            if missing:
                ui.write("info", "Not configured:  " + "  ".join(missing))

    if sys.stdin.isatty():
        status()
        ui.write("", "Ask a diagnostic question. Try: Check GPU load and power.")
        ui.write("info", "/chain  Review calls    /last  Raw evidence    /trace off  Hide calls")
        if controller:
            ui.write("user", "/models  Choose a model    /m 1  Switch directly    /status  Check service")
    while True:
        try:
            raw = pending if pending is not None else ui.read(title())
            pending = None
            q = raw.strip()
            if not q:
                continue
            if q.lower() in {"exit", "quit", ":q", "/q", "/exit", "/quit"}:
                break
            ui.write("user", "\nYou  ›  " + q)
            cmd, _, value = q.partition(" ")
            cmd, value = cmd.lower(), value.strip()
            # Catalog requests and slash commands stay local and do not replace the previous diagnosis.
            answer = capability_answer(q, args)
            if answer:
                ui.write("answer", "N12  ·  Tools")
                ui.write("", answer)
                ui.write("info", "Local tool catalog · No telemetry requested")
                continue
            if cmd == "/help":
                ui.write("", "/tools  Tool catalog    /status  Settings    /trace [on|off]  Live calls\n"
                         "/chain  Review tool calls    /last  Inspect raw evidence\n"
                         "/again  Run again    /profile " + "|".join(PROFILES) +
                         "\n/clear  Clear chat and history    /quit  Exit")
                if controller:
                    ui.write("", "/models  Choose a model    /m 2 or /m 1.7b-q8  Switch directly")
                continue
            if cmd == "/clear":
                ui.clear()
                last = last_chain = None
                continue
            if cmd == "/status":
                if controller:
                    controller.verify()
                status()
                continue
            if cmd == "/trace" and value in ("", "on", "off"):
                trace = value == "on" if value else not trace
                ui.write("info", "trace " + ("on" if trace else "off"))
                continue
            if cmd == "/profile" and value in PROFILES:
                args.profile = value
                status()
                continue
            # Update the chat profile and client only after the server has verified the new weights.
            if cmd in ("/models", "/model", "/m"):
                if not controller:
                    raise ValueError("Use ./chat on the Jetson to switch models.")
                if not value:
                    value = ui.choose_model(controller)
                    if not value:
                        continue
                if not sys.stdin.isatty():
                    raise ValueError("Use an interactive session or ./chat use to switch models.")
                from n12_agent.backends import build_model
                ui.draw(title(), busy="Checking and loading model…")
                selected = controller.select(value, progress=lambda message: ui.draw(title(), busy=message))
                model, name = build_model(backend="local", model_name=selected.alias, local_port=args.model_port)
                args.profile = selected.profile
                ui.write("answer", "Verified  " + controller.label)
                continue
            # /chain and /last reuse recorded evidence. Only /again sends the question back to the agent.
            if cmd in ("/again", "/last", "/chain"):
                if last is None:
                    raise ValueError("No previous diagnosis.")
                if cmd in ("/last", "/chain"):
                    ui.write("", f"{last.model}  ·  {last.question}")
                    last_chain.replay(ui)
                    show(ui, last, True)
                    if cmd == "/chain":
                        continue
                    for obs in last.observations:
                        if obs.ok:
                            ui.write("", f"{obs.evidence_id}  " + json.dumps(obs.data, ensure_ascii=False))
                    continue
                q = last.question
                ui.write("", q)
            elif q.startswith("/"):
                raise ValueError("Unknown command or invalid arguments. Type /help.")
            ui.draw(title(), busy="Diagnosing…")
            if controller:
                controller.verify()
            turn += 1
            # Create a fresh trace per question. The visible transcript is not sent as model history.
            chain = ToolChain(ui, title(), trace)
            last = run(question=q, model=model, model_name=name, telemetry=telemetry,
                       profile=args.profile, case_id=f"{args.case_id}-{turn}" if args.case_id else None,
                       cache_mode=args.cache_mode, backend=args.backend, progress=chain)
            last_chain = chain
            show(ui, last, trace)
            failed |= last.outcome == "failed"
            append(args.log, last)
        except EOFError:
            break
        except KeyboardInterrupt:
            ui.write("info", "Cancelled. Type /quit to exit.")
        except (ValueError, RuntimeError, OSError) as exc:
            ui.write("error", f"Error  {exc}")
            failed = True
    return int(failed and not sys.stdin.isatty())
