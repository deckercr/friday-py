import importlib.util
import json
from pathlib import Path

import pytest

PATH = Path(__file__).parents[2] / "deploy/mindforge/workshop/talk.py"
spec = importlib.util.spec_from_file_location("talk", PATH)
talk = importlib.util.module_from_spec(spec)
spec.loader.exec_module(talk)


@pytest.fixture(autouse=True)
def _box(tmp_path, monkeypatch):
    monkeypatch.setattr(talk, "EVENTS", tmp_path / "events.jsonl")
    monkeypatch.setattr(talk, "WORDS", tmp_path / "words.jsonl")
    monkeypatch.setattr(talk, "there", lambda: True)


def stream(what):
    return {"type": "stream_event", "parent_tool_use_id": None, "event": {"type": what}}


def user(text):
    return {"type": "user", "parent_tool_use_id": None, "message": {"role": "user", "content": [{"type": "text", "text": text}]}}


def says(*parts, count=9, parent=None):
    return {"type": "assistant", "parent_tool_use_id": parent,
            "message": {"content": list(parts), "usage": {"output_tokens": count}}}


def text(words):
    return {"type": "text", "text": words}


def use(name, id="c1", **given):
    return {"type": "tool_use", "id": id, "name": name, "input": given}


def result(output="", error=False, id="c1"):
    return {"type": "user", "parent_tool_use_id": None, "message": {"role": "user", "content": [
        {"type": "tool_result", "tool_use_id": id, "is_error": error, "content": output}]}}


def ran(command, output="", error=False):
    return [stream("message_start"), says(use("run_shell_command", command=command)), stream("message_stop"), result(output, error)]


def report(*events):
    talk.EVENTS.write_text("".join(json.dumps(e) + "\n" for e in events))
    return talk.report()


DONE = [stream("message_start"), says(text("All done.")), stream("message_stop")]


def test_nothing_yet():
    assert talk.report()["state"] == "idle"
    assert report({"type": "system", "subtype": "session_start"})["state"] == "idle"


def test_a_job_from_start_to_end():
    start = [user("Fix it"), stream("message_start"), says(text("I'll look."), count=0), says(use("run_shell_command", command="ls"))]
    r = report(*start, stream("message_stop"))
    assert (r["state"], r["asked"], r["now"]["what"]) == ("working", "Fix it", "ls")
    r = report(*start, stream("message_stop"), result("a.py"))
    assert (r["state"], r["now"], r["count"], r["steps"][0]["ok"]) == ("working", None, 1, True)
    r = report(*start, stream("message_stop"), result("a.py"), *DONE)
    assert (r["state"], r["said"]) == ("done", "All done.")


def test_the_next_job_starts_afresh():
    r = report(user("One"), *ran("pytest", "3 passed"), *DONE, user("Two"))
    assert (r["state"], r["asked"], r["said"], r["tests"], r["count"]) == ("working", "Two", "", None, 0)


@pytest.mark.parametrize("last", [
    [says({"type": "thinking", "thinking": "hm"})],
    [says(text("One, two,"), count=0)],
    [],
])
def test_cut_off_is_not_done(last):
    assert report(user("Count"), stream("message_start"), *last, stream("message_stop"))["state"] == "stopped"


def test_a_session_that_ended_is_not_working(monkeypatch):
    monkeypatch.setattr(talk, "there", lambda: False)
    r = report(user("Go"), stream("message_start"))
    assert (r["state"], r["session"]) == ("stopped", False)


@pytest.mark.parametrize("command,output,error,tests", [
    ("uv run pytest -q", "12 passed in 1s", False, "passed"),
    ("uv run pytest -q | tail -3", "1 failed, 11 passed", False, "failed"),
    ("uv run pytest -q", "", True, "failed"),
    ("uv run pytest -q > log", "", False, "unclear"),
    ("node --test", "# pass 4\n# fail 0", False, "passed"),
    ("bash test-restore.sh", "PASS everything", False, "passed"),
    ("cat test-restore.sh", "PASS", False, None),
    ("grep -r pytest .", "3 passed", False, None),
    ("ls", "", False, None),
])
def test_what_a_test_run_came_to(command, output, error, tests):
    assert report(user("Go"), *ran(command, output, error))["tests"] == tests


def test_passing_tests_count_only_for_the_code_they_ran_on():
    edit = [stream("message_start"), says(use("edit", file_path="a.py")), stream("message_stop"), result("ok")]
    assert report(user("Go"), *ran("pytest", "1 passed"), *edit)["tests"] == "changed since"
    assert report(user("Go"), *ran("pytest", "1 passed"), *edit, *ran("pytest", "1 failed"))["tests"] == "failed"


def test_a_helpers_steps_and_broken_lines_are_left_out():
    talk.EVENTS.write_text("\n".join([json.dumps(user("Go")), "{broken", "[]", json.dumps(says(text("helper"), parent="p1"))]) + "\n")
    r = talk.report()
    assert (r["state"], r["said"]) == ("working", "")


def test_words_are_passed_on_as_one_line(monkeypatch):
    monkeypatch.setattr(talk, "begin", lambda: {"ok": True, "started": False})
    assert talk.ask('Say "hi"\nthen stop')["ok"]
    assert json.loads(talk.WORDS.read_text()) == {"type": "submit", "text": 'Say "hi"\nthen stop'}
    assert not talk.ask("  ")["ok"]


def test_nothing_is_written_when_it_did_not_start(monkeypatch):
    monkeypatch.setattr(talk, "begin", lambda: {"ok": False, "why": "no"})
    assert talk.ask("hi") == {"ok": False, "why": "no"} and not talk.WORDS.exists()


def test_only_work_is_stopped(monkeypatch):
    keys = []
    monkeypatch.setattr(talk, "tmux", lambda *a: keys.append(a[-1]) or True)
    monkeypatch.setattr(talk.time, "sleep", lambda s: None)
    report(user("Go"), *DONE)
    assert not talk.stop()["ok"] and keys == []
    report(user("Go"), stream("message_start"))
    assert talk.stop()["ok"] and keys == ["Escape", "C-c"]
