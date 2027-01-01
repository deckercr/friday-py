#!/usr/bin/env python3
"""Qwen Code's status, in the shape ccstatusline expects from Claude Code."""
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

STARTED = Path.home() / ".cache" / "friday-statusline"


def mark_for(session: str) -> Path:
    return STARTED / (re.sub(r"[^A-Za-z0-9-]", "", session)[:80] or "unknown")


def session_ms(session: str, now: float) -> int:
    """Since this session was first seen: Qwen Code doesn't say when it began."""
    mark = mark_for(session)
    try:
        STARTED.mkdir(parents=True, exist_ok=True)
        if not mark.exists():
            mark.write_text(str(now))
        return max(0, int((now - float(mark.read_text())) * 1000))
    except (OSError, ValueError):
        return 0


def reply_speed(status: dict) -> str:
    """Tokens a second over the newest reply, reading the prompt included.

    Qwen Code only gives totals for the session, so the last ones are kept."""
    models = ((status.get("metrics") or {}).get("models") or {}).values()
    wrote = sum((m.get("tokens") or {}).get("completion") or 0 for m in models)
    took = sum((m.get("api") or {}).get("total_latency_ms") or 0 for m in models)
    mark = mark_for(str(status.get("session_id") or "")).with_suffix(".speed")
    try:
        before = json.loads(mark.read_text())
        old_wrote, old_took, shown = int(before[0]), float(before[1]), str(before[2])
    except (OSError, ValueError, TypeError, LookupError):
        old_wrote, old_took, shown = 0, 0.0, ""
    if wrote < old_wrote or took < old_took:  # the totals began again
        old_wrote, old_took, shown = 0, 0.0, ""
    if wrote > old_wrote and took > old_took:
        shown = f"{(wrote - old_wrote) * 1000 / (took - old_took):.0f} tok/s"
    if (wrote, took) != (old_wrote, old_took):
        try:
            STARTED.mkdir(parents=True, exist_ok=True)
            mark.write_text(json.dumps([wrote, took, shown]))
        except OSError:
            pass
    return f"Speed: {shown or '-'}"


def convert(status: dict, now: float) -> dict:
    made = dict(status)
    made["cwd"] = (status.get("workspace") or {}).get("current_dir") or os.getcwd()
    window = dict(status.get("context_window") or {})
    if not isinstance(window.get("current_usage"), dict):
        window["current_usage"] = {"input_tokens": window.get("current_usage") or 0, "output_tokens": 0,
                                   "cache_creation_input_tokens": 0, "cache_read_input_tokens": 0}
    made["context_window"] = window
    name = (status.get("model") or {}).get("display_name") or "Qwen"
    made["model"] = {"id": name, "display_name": "Qwen4 35B" if name.startswith("qwen4-35b") else name}
    # It runs on our own card, so it costs nothing; the line shows the speed instead.
    made["cost"] = {"total_cost_usd": 0, "total_duration_ms": session_ms(str(status.get("session_id") or ""), now)}
    return made


if __name__ == "__main__":
    status = json.load(sys.stdin)
    text = json.dumps(convert(status, time.time()))
    sys.exit(subprocess.run(["ccstatusline", "--config", "/opt/friday/ccstatusline.json"], input=text, text=True, timeout=10,
                            env={**os.environ, "FRIDAY_SPEED": reply_speed(status)}).returncode)
