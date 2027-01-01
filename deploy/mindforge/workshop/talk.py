#!/usr/bin/python3 -I
"""Runs inside the box, for Friday: passes words on to the one Qwen Code session
and says what it did. Always answers with one line of JSON.

  talk.py begin [new|continue]  start the session if there is none
  talk.py begin fresh           close the session, unless it is working, and start another
  talk.py ask                   the words on stdin, into the session (started if need be)
  talk.py stop                  stop what it is doing; the session stays
  talk.py report                what it was asked last, did, said, and where it stands
"""
import fcntl
import json
import os
import re
import shlex
import subprocess
import sys
import time
import uuid
from pathlib import Path

FOLDER = Path.home() / ".qwen" / "friday"
EVENTS, WORDS, JOBS = FOLDER / "events.jsonl", FOLDER / "words.jsonl", FOLDER / "jobs.jsonl"
START_SECONDS = 20
STOP_SECONDS = 6
LOST_SECONDS = 60  # it takes new words within a second when it has nothing else to do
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


def busy() -> bool:
    """Its screen offers this only while it works. When a step was cut off, its events never say it stopped."""
    shown = subprocess.run(["tmux", "-L", "friday", "capture-pane", "-p", "-t", "=qwen:"], stdin=subprocess.DEVNULL,
                           stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    return b"esc to cancel" in shown.stdout


def there() -> bool:
    return tmux("has-session", "-t", "=qwen")


def begin(start: str = "new") -> dict:
    if there():
        return {"ok": True, "started": False}
    if subprocess.run(["/opt/friday/session.sh", "begin", start], stdin=subprocess.DEVNULL,
                      stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode != 0:
        return {"ok": False, "why": "Qwen Code didn't start."}  # the files are still the last session's
    deadline = time.monotonic() + START_SECONDS
    # Words written before its first event would be lost.
    while time.monotonic() < deadline:
        if EVENTS.exists() and b"session_start" in EVENTS.read_bytes()[:4096]:
            return {"ok": True, "started": True}
        time.sleep(0.2)
    return {"ok": False, "why": "Qwen Code didn't start."}


def fresh() -> dict:
    """A new session in place of the one there is. The old one's conversation is
    kept by Qwen Code (/resume)."""
    if there():
        if busy():
            return {"ok": False, "why": "Qwen Code is still working, so the session was left as it is."}
        if any(job["state"] == "waiting" for job in jobs(runs())):
            return {"ok": False, "why": "Qwen Code was just given something, so the session was left as it is."}
        tmux("kill-session", "-t", "=qwen")
        deadline = time.monotonic() + STOP_SECONDS
        while there():
            if time.monotonic() > deadline:
                return {"ok": False, "why": "The old session didn't close."}
            time.sleep(0.2)
    return begin()


def ask(text: str) -> dict:
    if not text.strip():
        return {"ok": False, "why": "There was nothing to pass on."}
    begun = begin()
    if begun["ok"]:
        job = {"id": uuid.uuid4().hex[:12], "text": text, "at": time.time()}
        with JOBS.open("a") as given:
            given.write(json.dumps(job) + "\n")
        begun["job"] = job["id"]
        with WORDS.open("a") as words:
            words.write(json.dumps({"type": "submit", "text": text}) + "\n")
    return begun


def stop() -> dict:
    if not there():
        return {"ok": False, "why": "Qwen Code isn't open."}
    if report()["state"] != "working":
        return {"ok": False, "why": "Qwen Code wasn't doing anything."}
    at = len(runs())
    tmux("send-keys", "-t", "=qwen:", "Escape")
    time.sleep(0.8)
    # It puts the stopped words back in its input line; the next ones would be added to them.
    tmux("send-keys", "-t", "=qwen:", "C-c")
    deadline = time.monotonic() + STOP_SECONDS
    while time.monotonic() < deadline:
        if len(runs()) > at or report()["state"] != "working" or not busy():
            return {"ok": True}
        time.sleep(0.4)
    return {"ok": False, "why": "Qwen Code was told to stop, but still seems to be working."}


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


# Commands that only look; anything else run after the tests may have changed the code they ran on.
READS = frozenset("cat ls head tail less grep rg find which echo printf wc sort uniq cut tr nl diff cmp file stat du df pwd cd date "
                  "true false test [ sleep jq ps pgrep basename dirname realpath tree column".split())
# Options that make one of those write a file, or run something else.
WRITES = {"find": re.compile(r"-(?:delete|exec|ok|fprint|fls)"), "sort": re.compile(r"-[a-zA-Z]*o|--output"), "tree": re.compile(r"-o"),
          "sed": re.compile(r"-[nErsuz]*i|--in-place")}
GIT_READS = frozenset("status diff log show rev-parse ls-files blame grep describe".split())


def changes(command: str) -> bool:
    """Could what this command does after its last test run have changed a file?"""
    try:
        words = shlex.shlex(command.replace("\n", " ; "), posix=True, punctuation_chars=True)
        words.whitespace_split = True
        words = list(words)
    except ValueError:
        return True
    parts, part = [], []
    for word in words:
        if set(word) <= set(";&|()"):  # they can come as one word: "ls;(rm x)"
            if set(word) & set(";&|"):
                parts.append(part)
                part = []
            if "(" in word:
                part.append("(")
        else:
            part.append(word)
    parts.append(part)
    tested = max((n for n, part in enumerate(parts) if TESTS.search(" ".join(part)) and not LOOKS.match(" ".join(part))), default=-1)
    for part in parts[tested + 1:]:
        for n, word in enumerate(part):
            to = (part[n + 1:n + 2] or [""])[0]
            if word.startswith("<<") or word == "(" or "$(" in word or "`" in word:
                return True  # a command inside the command
            if set(word) <= set("<>&|;()") and ("(" in word or ">" in word) and not (
                    to in ("/dev/null", "/dev/stdout", "/dev/stderr") or (word == ">&" and re.fullmatch(r"\d+|-", to))):
                return True
        while part and (re.match(r"^\w+=", part[0]) or part[0].rpartition("/")[2] == "env"):
            part = part[1:]
        if not part:
            continue
        name = part[0].rpartition("/")[2]
        if name == "git":
            if (part[1:2] or [""])[0] not in GIT_READS:
                return True
        elif name not in READS and name != "sed":
            return True
        elif name in WRITES and any(WRITES[name].match(word) for word in part[1:]):
            return True
    return False


def runs() -> list[dict]:
    """What each prompt came to, oldest first."""
    found, waiting, worded, final = [], {}, False, False
    run = None

    def begun(asked: str) -> dict:
        found.append({"state": "working", "asked": asked, "said": "", "tests": None, "steps": [], "waiting": waiting})
        return found[-1]

    for event in events():
        kind = event.get("type")
        if kind == "system" and event.get("subtype") == "session_end":
            if run and run["state"] == "working":
                run["state"] = "stopped"
        elif kind == "stream_event":
            what = event["event"].get("type")
            if what == "message_start":
                run = run or begun("")
                run["state"], worded, final = "working", False, False
            elif what == "message_stop" and run and not waiting:
                run["state"] = "done" if worded and final else "stopped"
        elif kind == "assistant":
            run = run or begun("")
            message = event["message"]
            for part in message.get("content") or []:
                if part.get("type") == "text" and part.get("text", "").strip():
                    run["said"], worded = part["text"].strip(), True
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
                if run and run["state"] == "working":
                    run["state"] = "stopped"
                waiting, worded, final = {}, False, False
                run = begun(told(parts))
                continue
            for part in results:
                step = waiting.pop(part.get("tool_use_id"), None)
                if step is None or run is None:
                    continue
                output = told(part.get("content"))
                step["ok"] = not part.get("is_error")
                run["tests"] = verdict(step, output) or run["tests"]
                if run["tests"] and (step["tool"] in ("write_file", "edit", "replace", "notebook_edit")
                                     or (step["tool"] == "run_shell_command" and changes(step["what"]))):
                    run["tests"] = "changed since"  # what passed was the code before this
                run["steps"].append(step)
    return found


def jobs(found: list[dict]) -> list[dict]:
    """How each job Friday passed on stands: its words are looked up among the prompts, in order."""
    if not JOBS.exists():
        return []
    given = []
    for line in JOBS.read_text().splitlines():
        try:
            given.append(json.loads(line))
        except ValueError:
            continue
    told_of, at = [], 0
    for job in given:
        words = " ".join(job["text"].split())
        match = next((n for n in range(at, len(found)) if words in " ".join(found[n]["asked"].split())), None)
        if match is None and found and found[-1]["state"] != "working":
            # Words that come while it works can be taken into that job, with no prompt of their own.
            wrote, now = EVENTS.stat().st_mtime, time.time()
            if now - wrote > 3 and wrote > job.get("at", now) + 1:
                match = len(found) - 1
            elif now - max(wrote, job.get("at", now)) > LOST_SECONDS:
                told_of.append({"id": job["id"], "state": "stopped", "asked": job["text"][:200]})
                continue
        if match is None:
            told_of.append({"id": job["id"], "state": "waiting", "asked": job["text"][:200]})
            continue
        # Several waiting jobs can reach it as one prompt, so the same one may match again.
        at, run = match, found[match]
        told_of.append({"id": job["id"], "state": run["state"], "asked": job["text"][:200], "said": run["said"][:600], "tests": run["tests"]})
    return told_of[-20:]


def report() -> dict:
    found = runs()
    running = there()
    if not running:
        for run in found:
            run["state"] = "stopped" if run["state"] == "working" else run["state"]
    last = found[-1] if found else {"state": "idle", "asked": "", "said": "", "tests": None, "steps": [], "waiting": {}}
    passed_on = jobs(found)
    if not running:
        for job in passed_on:
            job["state"] = "stopped" if job["state"] == "waiting" else job["state"]
    return {"ok": True, "session": running, "state": last["state"], "asked": last["asked"][:600], "said": last["said"][:3000],
            "tests": last["tests"], "steps": [{**s, "what": s["what"][:200]} for s in last["steps"][-12:]], "count": len(last["steps"]),
            "now": next(({**s, "what": s["what"][:200]} for s in last["waiting"].values()), None) if last["state"] == "working" else None,
            "jobs": passed_on, "quiet": round(time.time() - EVENTS.stat().st_mtime) if EVENTS.exists() else None}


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
            if args[1:] == ["fresh"]:
                return fresh()
            return begin("continue" if args[1:] == ["continue"] else "new")
        if what == "ask":
            return ask(sys.stdin.read())
        if what == "stop":
            return stop()
    return {"ok": False, "why": "Unknown request."}


if __name__ == "__main__":
    print(json.dumps(main(sys.argv[1:])))
