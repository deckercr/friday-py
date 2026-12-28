#!/usr/bin/python3 -I
"""Runs inside the box, for Friday: passes words on to the one Qwen Code session
and says what it did. Always answers with one line of JSON.

  talk.py begin [new|continue]  start the session if there is none
  talk.py ask                   the words on stdin, into the session (started if need be)
  talk.py stop                  stop what it is doing; the session stays
  talk.py report                what it was asked last, did, said, and where it stands
"""
import fcntl
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

FOLDER = Path.home() / ".qwen" / "friday"
EVENTS, WORDS = FOLDER / "events.jsonl", FOLDER / "words.jsonl"
START_SECONDS = 20
READ_BYTES = 30_000_000  # the end of a long session is enough
# Never a real event's own text: these fields come before any content.
PIECE = re.compile(rb'^.{0,300}"type":"content_block_')
TESTS = re.compile(r"\b(?:pytest|unittest|vitest|jest|tox|ctest)\b|\b(?:npm|pnpm|yarn|bun)\s+(?:run\s+)?test\b"
                   r"|\b(?:node\s+--test|cargo\s+test|go\s+test|make\s+(?:test|check))\b|\btest[\w-]*\.sh\b")
LOOKS = re.compile(r"^\s*(?:cat|ls|head|tail|less|grep|rg|find|which|pip|uv\s+(?:sync|add|pip)|npm\s+i)\b")
FAILED = re.compile(r"\b[1-9]\d*\s+(?:failed|failing|failures?|errors?)\b|\bFAILED\b|^not ok\b|\bfail [1-9]", re.M)
PASSED = re.compile(r"\b[1-9]\d*\s+(?:passed|passing)\b|^OK\b|^ok \d|\bpass [1-9]|\btests? passed\b|\bPASS\b", re.M)


def tmux(*args: str) -> bool:
    return subprocess.run(["tmux", "-L", "friday", *args], stdin=subprocess.DEVNULL,
                          stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode == 0


def there() -> bool:
    return tmux("has-session", "-t", "=qwen")


def begin(start: str = "new") -> dict:
    if there():
        return {"ok": True, "started": False}
    subprocess.run(["/opt/friday/session.sh", "begin", start], stdin=subprocess.DEVNULL,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    deadline = time.monotonic() + START_SECONDS
    # Words written before its first event would be lost.
    while time.monotonic() < deadline:
        if EVENTS.exists() and b"session_start" in EVENTS.read_bytes()[:4096]:
            return {"ok": True, "started": True}
        time.sleep(0.2)
    return {"ok": False, "why": "Qwen Code didn't start."}


def ask(text: str) -> dict:
    if not text.strip():
        return {"ok": False, "why": "There was nothing to pass on."}
    begun = begin()
    if begun["ok"]:
        with WORDS.open("a") as words:
            words.write(json.dumps({"type": "submit", "text": text}) + "\n")
    return begun


def stop() -> dict:
    if not there():
        return {"ok": False, "why": "Qwen Code isn't open."}
    if report()["state"] != "working":
        return {"ok": False, "why": "Qwen Code wasn't doing anything."}
    tmux("send-keys", "-t", "=qwen:", "Escape")
    time.sleep(0.8)
    # It puts the stopped words back in its input line; the next ones would be added to them.
    tmux("send-keys", "-t", "=qwen:", "C-c")
    return {"ok": True}


def events():
    if not EVENTS.exists():
        return
    with EVENTS.open("rb") as file:
        size = file.seek(0, os.SEEK_END)
        file.seek(max(0, size - READ_BYTES))
        if size > READ_BYTES:
            file.readline()
        for line in file:
            if PIECE.match(line):
                continue
            try:
                event = json.loads(line)
            except ValueError:
                continue
            if isinstance(event, dict) and not event.get("parent_tool_use_id"):  # its helpers' own steps aside
                yield event


def told(content) -> str:
    if isinstance(content, str):
        return content
    return "\n".join(part.get("text", "") for part in content or [] if isinstance(part, dict))


def verdict(step: dict, output: str) -> str | None:
    """What a test run came to: a pipe can hide its exit code, so its words count too."""
    if step["tool"] != "run_shell_command" or not TESTS.search(step["what"]) or LOOKS.match(step["what"]):
        return None
    if not step["ok"] or FAILED.search(output):
        return "failed"
    return "passed" if PASSED.search(output) else "unclear"


def report() -> dict:
    state, asked, said, tests, steps, waiting = "idle", "", "", None, [], {}
    worded = final = False
    for event in events():
        kind = event.get("type")
        if kind == "system" and event.get("subtype") == "session_end":
            state = "stopped" if state == "working" else state
        elif kind == "stream_event":
            what = event["event"].get("type")
            if what == "message_start":
                state, worded, final = "working", False, False
            elif what == "message_stop" and not waiting:
                state = "done" if worded and final else "stopped"
        elif kind == "assistant":
            message = event["message"]
            for part in message.get("content") or []:
                if part.get("type") == "text" and part.get("text", "").strip():
                    said, worded = part["text"].strip(), True
                elif part.get("type") == "tool_use":
                    given = part.get("input") or {}
                    what = next((str(given[k]) for k in ("command", "file_path", "url", "skill", "query", "pattern", "description")
                                 if given.get(k)), "")
                    waiting[part["id"]] = {"tool": part.get("name", ""), "what": what, "ok": None}
            # Only an answer that came to its end carries a count.
            final = (message.get("usage") or {}).get("output_tokens", 0) > 0
        elif kind == "user":
            parts = event["message"].get("content")
            results = [p for p in parts if isinstance(p, dict) and p.get("type") == "tool_result"] if isinstance(parts, list) else []
            if not results:
                state, asked, said, tests, steps, waiting = "working", told(parts), "", None, [], {}
                continue
            for part in results:
                step = waiting.pop(part.get("tool_use_id"), None)
                if step is None:
                    continue
                output = told(part.get("content"))
                step["ok"] = not part.get("is_error")
                tests = verdict(step, output) or tests
                if tests and step["tool"] in ("write_file", "edit", "replace"):
                    tests = "changed since"  # what passed was the code before this
                steps.append(step)
    running = there()
    if not running and state == "working":
        state = "stopped"
    return {"ok": True, "session": running, "state": state, "asked": asked[:600], "said": said[:3000], "tests": tests,
            "steps": [{**s, "what": s["what"][:200]} for s in steps[-12:]], "count": len(steps),
            "now": next(({**s, "what": s["what"][:200]} for s in waiting.values()), None) if state == "working" else None,
            "quiet": round(time.time() - EVENTS.stat().st_mtime) if EVENTS.exists() else None}


def main(args: list[str]) -> dict:
    if not (Path.home() / "friday-py" / ".git").exists():
        return {"ok": False, "why": "My copy of the code is still being fetched."}
    FOLDER.mkdir(parents=True, exist_ok=True)
    what = args[0] if args else ""
    if what == "report":
        return report()
    with (FOLDER / "lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if what == "begin":
            return begin("continue" if args[1:] == ["continue"] else "new")
        if what == "ask":
            return ask(sys.stdin.read())
        if what == "stop":
            return stop()
    return {"ok": False, "why": "Unknown request."}


if __name__ == "__main__":
    print(json.dumps(main(sys.argv[1:])))
