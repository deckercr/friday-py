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
    monkeypatch.setattr(talk, "JOBS", tmp_path / "jobs.jsonl")
    monkeypatch.setattr(talk, "there", lambda: True)
    monkeypatch.setattr(talk, "busy", lambda: False)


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


@pytest.mark.parametrize("command,after", [
    ("printf broken > a.py", "changed since"), ("sed -i s/a/b/ a.py", "changed since"), ("cd x && git checkout .", "changed since"),
    ("python3 fix.py", "changed since"), ("ls\nrm a.py", "changed since"), ("cat <<E > a.py\nx\nE", "changed since"), ("echo 'oops", "changed since"),
    ("git status && git diff | head -5", "passed"), ("cd x; ls -la 2>&1 | tail -3", "passed"), ("grep -n 'a|b' a.py 2>/dev/null", "passed"),
    ("sed -n 1,5p a.py", "passed"),
    ("echo $(rm a.py)", "changed since"), ('echo "$(rm a.py)"', "changed since"), ("echo `rm a.py`", "changed since"), ("X=$(rm a.py)", "changed since"),
    ("diff a.py <(rm b.py)", "changed since"), ("ls &&(rm a.py)", "changed since"),
    ("env rm a.py", "changed since"), ("env A=1 rm a.py", "changed since"), ("env -i rm a.py", "changed since"),
    ("echo hi >1", "changed since"), ("echo hi > 2.py", "changed since"), ("ls &>1", "changed since"),
    ("sed -ni s/a/b/ a.py", "changed since"), ("sort -o a.py a.py", "changed since"), ("find . -fprint a.py", "changed since"),
    ("env", "passed"), ("env A=1 grep -n x a.py", "passed"), ("ls >/dev/null 2>&1", "passed"), ("ls >&2; ls 2>&-", "passed"),
    ("grep -n 'def f(' a.py", "passed"), ("sed -n -e s/i/j/p a.py", "passed"),
])
def test_a_command_that_may_change_code_ends_the_verdict(command, after):
    assert report(user("Go"), *ran("pytest", "1 passed"), *ran(command))["tests"] == after


def test_only_what_comes_after_the_tests_counts():
    assert report(user("Go"), *ran("printf x > a.py; pytest -q 2>&1 | tail -3", "1 passed"))["tests"] == "passed"
    assert report(user("Go"), *ran("pytest -q; printf x > a.py", "1 passed"))["tests"] == "changed since"
    assert report(user("Go"), *ran("(cd x; pytest -q);rm a.py", "1 passed"))["tests"] == "changed since"
    assert report(user("Go"), *ran("(cd x; pytest -q) 2>&1 | tail -3", "1 passed"))["tests"] == "passed"


def test_each_job_is_told_by_its_own_number(monkeypatch):
    monkeypatch.setattr(talk, "begin", lambda: {"ok": True, "started": False})
    a, b, c = (talk.ask(words)["job"] for words in ("Fix  it", "Test it", "Later"))
    r = report(user("typed by hand"), *DONE, user("Fix it"), *ran("pytest", "2 passed"), *DONE, user("Test it"), stream("message_start"))
    assert [(j["id"], j["state"], j.get("tests")) for j in r["jobs"]] == [(a, "done", "passed"), (b, "working", None), (c, "waiting", None)]
    monkeypatch.setattr(talk, "there", lambda: False)
    assert [j["state"] for j in talk.report()["jobs"]] == ["done", "stopped", "stopped"]


def test_a_start_that_failed_is_not_a_start(monkeypatch):
    report({"type": "system", "subtype": "session_start"})  # left by the last session
    monkeypatch.setattr(talk, "there", lambda: False)
    monkeypatch.setattr(talk.subprocess, "run", lambda *a, **k: talk.subprocess.CompletedProcess(a, 5))
    assert not talk.begin()["ok"]


def test_a_fresh_session_closes_the_old_one_but_never_one_at_work(monkeypatch):
    here, told = [True], []

    def tmux(*args):
        told.append(args[0])
        here[0] = False
        return True
    monkeypatch.setattr(talk, "there", lambda: here[0])
    monkeypatch.setattr(talk, "tmux", tmux)
    monkeypatch.setattr(talk, "begin", lambda: {"ok": True, "started": not here[0]})
    monkeypatch.setattr(talk, "busy", lambda: True)
    assert "still working" in talk.fresh()["why"] and here[0] and not told
    monkeypatch.setattr(talk, "busy", lambda: False)
    assert talk.fresh() == {"ok": True, "started": True} and told == ["kill-session"]
    here[0] = True
    monkeypatch.setattr(talk, "tmux", lambda *a: False)
    monkeypatch.setattr(talk, "STOP_SECONDS", 0)
    assert not talk.fresh()["ok"]


def test_a_fresh_session_waits_for_words_just_passed_on(monkeypatch):
    monkeypatch.setattr(talk, "begin", lambda: {"ok": True, "started": False})
    told = []
    monkeypatch.setattr(talk, "tmux", lambda *a: told.append(a[0]))
    report(user("Go"), *DONE)
    talk.ask("Say pear")
    assert "just given" in talk.fresh()["why"] and not told


def test_stopped_only_when_it_shows(monkeypatch):
    monkeypatch.setattr(talk, "tmux", lambda *a: True)
    monkeypatch.setattr(talk, "STOP_SECONDS", 0.05)
    report(user("Go"), stream("message_start"))
    monkeypatch.setattr(talk, "busy", lambda: True)
    monkeypatch.setattr(talk.time, "sleep", lambda s: None)
    assert "still seems" in talk.stop()["why"]


def test_a_job_taken_into_the_one_before_ends_with_it(monkeypatch):
    monkeypatch.setattr(talk, "begin", lambda: {"ok": True, "started": False})
    now = talk.time.time()
    monkeypatch.setattr(talk.time, "time", lambda: now)
    for words in ("Say apple", "Say pear"):
        talk.ask(words)
    report(user("Say apple"), *DONE)
    states = lambda: [j["state"] for j in talk.report()["jobs"]]  # noqa: E731
    import os
    os.utime(talk.EVENTS, (now + 5, now + 5))
    now += 6
    assert states() == ["done", "waiting"]  # its own prompt may be about to come
    now += 5
    assert states() == ["done", "done"]
    os.utime(talk.EVENTS, (now - 60, now - 60))
    assert states() == ["done", "waiting"]
    now += 61
    assert states() == ["done", "stopped"]
