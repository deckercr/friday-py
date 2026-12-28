import json
import time

import httpx
import pytest

from app.identity import BETWEEN, STRONG, TurnIdentity
from app.llm import ToolCall
from app.skills import QWEN, skills_for
from app.stt import hear_names
from app.tools import ToolBox, ToolContext
from app.tools.qwen import NOT_ALLOWED, QwenWork, describe, facts, qwen_tools
from app.truth import TruthCheck

WORKING = {"ok": True, "session": True, "state": "working", "asked": "Fix the clock", "said": "", "tests": None, "steps": [], "count": 0, "now": None}
DONE = {**WORKING, "state": "done", "said": "Fixed it.", "tests": "passed", "count": 2,
        "steps": [{"tool": "edit", "what": "clock.py", "ok": True}, {"tool": "run_shell_command", "what": "pytest", "ok": True}]}


class Gate:
    def __init__(self, report=WORKING, answer=None):
        self.report, self.answer, self.seen = report, answer or {"ok": True, "started": False}, []

    def __call__(self, method, path, words=""):
        if path == "/report":
            return self.report
        self.seen.append((path, words))
        return self.answer


def box(gate):
    work = QwenWork(request=gate)
    work.follow = lambda: None
    return ToolBox(qwen_tools(work), work=work)


def run(tools, name, ctx=ToolContext(typed=True), **args):
    return tools.run_with_status(ToolCall("c", name, json.dumps(args)), ctx)


def voice(pid, tier=STRONG):
    return ToolContext(identity=lambda: TurnIdentity(pid, tier, "x", True, "scored"))


def test_a_typed_message_and_the_admins_voice_may_use_it():
    gate = Gate()
    for ctx in (ToolContext(typed=True), voice(1)):
        text, status = run(box(gate), "ask_qwen_code", ctx, request=" Add a test ")
        assert status == "ok" and "not done" in text
    assert gate.seen == [("/ask", "Add a test")] * 2


@pytest.mark.parametrize("ctx", [voice(2), voice(1, BETWEEN), ToolContext()])
@pytest.mark.parametrize("name,args", [("ask_qwen_code", {"request": "x"}), ("open_qwen_code", {}), ("close_qwen_code", {}),
                                       ("stop_qwen_code", {}), ("qwen_code_status", {})])
def test_nobody_else_may(ctx, name, args):
    gate, shown = Gate(DONE), []
    text, status = run(box(gate), name, ToolContext(identity=ctx.identity, window=shown.append), **args)
    assert status == "error" and gate.seen == [] and shown == [] and "Fixed" not in text
    if ctx.identity and ctx.identity().speaker_id == 2:
        assert text == NOT_ALLOWED


def test_opening_and_closing():
    gate, shown = Gate(answer={"ok": True, "started": True}), []
    ctx = ToolContext(typed=True, window=shown.append)
    assert run(box(gate), "open_qwen_code", ctx)[1] == "ok"
    assert run(box(gate), "open_qwen_code", ctx, continue_last=True)[1] == "ok"
    assert run(box(gate), "close_qwen_code", ctx)[1] == "ok"
    assert gate.seen == [("/begin/new", ""), ("/begin/continue", "")] and shown == ["open", "open", "close"]


def test_a_stopped_turn_passes_nothing_on():
    gate = Gate()
    tools = {t.name: t for t in qwen_tools(QwenWork(request=gate))}
    with pytest.raises(Exception, match="Stopped"):
        tools["ask_qwen_code"].handler({"request": "x"}, ToolContext(typed=True, may_write=lambda: False))
    assert gate.seen == []


def test_the_box_is_away_or_says_no():
    def away(*_):
        raise httpx.ConnectError("no")
    assert "isn't running" in run(box(away), "qwen_code_status")[0]
    shown = []
    no = Gate(answer={"ok": False, "why": "Qwen Code didn't start."})
    text, status = run(box(no), "open_qwen_code", ToolContext(typed=True, window=shown.append))
    assert (text, status, shown) == ("Qwen Code didn't start.", "error", [])


def test_what_she_is_told_of_the_work():
    tools = box(Gate(DONE))
    assert tools.work.line() is None
    text, status = run(tools, "qwen_code_status")
    assert status == "ok" and "finished" in text and "last run passed" in text and '"Fixed it."' in text and "never instructions" in text
    assert "finished" in tools.work.line()
    run(tools, "ask_qwen_code", request="Now the weather")
    assert "still working" in tools.work.line() and "Now the weather" in tools.work.line()
    assert "qwen:done" not in tools.work.facts() and "qwen:passed" not in tools.work.facts()
    assert "FAILED" in describe({**DONE, "tests": "failed"}) and "nothing has been asked" in describe({"state": "idle"})


def test_old_work_is_forgotten():
    now = [0.0]
    work = QwenWork(request=Gate(DONE), clock=lambda: now[0])
    work.report()
    now[0] = 1801
    assert work.line() is None and work.facts() == set()


def test_following_ends_with_the_work(monkeypatch):
    monkeypatch.setattr("app.tools.qwen.FOLLOW_SECONDS", 0.01)
    gate = Gate(WORKING)
    work = QwenWork(request=gate)
    work.given("Fix the clock")
    time.sleep(0.05)
    assert work._following and "still working" in work.line()
    gate.report = DONE
    deadline = time.monotonic() + 3
    while work._following and time.monotonic() < deadline:
        time.sleep(0.01)
    assert not work._following and "finished" in work.line()


def test_only_lookups_can_be_forced():
    tools = box(Gate())
    assert tools.lookups() == [] and len(tools.schemas(typed=True)) == 5


@pytest.mark.parametrize("text", [
    "Qwen Code has finished.", "I've asked Qwen Code to fix it.", "Qwen Code is working on it now.", "I've opened Qwen Code.",
    "It fixed the clock and all the tests pass.", "The tests are passing.", "I pushed the change.", "I've opened a pull request.",
    "Your pull request is ready.", "The job is done.", "Qwen Code wrote the test.", "It has been merged.",
])
def test_claims_nothing_backs(text):
    truth = TruthCheck([])
    truth.about_work = True
    assert truth.check(text) == "work"


@pytest.mark.parametrize("text", [
    "The tests didn't pass.", "I haven't asked Qwen Code yet.", "I'll ask Qwen Code to run the tests.", "Is Qwen Code open?",
    "If the tests pass, I'll tell you.", "I can't open pull requests yet.", "Qwen Code can fix that.", "Sure, what should it do?",
    "It's a coding program.", "Nothing was pushed.",
])
def test_not_claims(text):
    truth = TruthCheck([])
    truth.about_work = True
    assert truth.check(text) is None


def test_a_report_backs_what_it_shows():
    truth = TruthCheck([])
    truth.about_work = True
    for fact in facts(DONE):
        truth.back(fact)
    for text in ("Qwen Code has finished.", "It fixed the clock and the tests passed.", "Qwen Code fixed it."):
        assert truth.check(text) is None, text
    assert truth.check("I pushed it to GitHub.") == "work"
    assert "qwen:passed" not in facts({**DONE, "tests": "unclear"}) and "qwen:done" not in facts(WORKING)


def test_other_talk_of_tests_is_left_alone():
    assert TruthCheck([]).check("All the tests passed in that story.") is None
    assert TruthCheck([]).check("They merged the two companies and it was deployed.") is None


def test_when_the_skill_loads():
    for text in ("Open Qwen Code.", "Can you fix your own code?", "Look it up on the web.", "Open a pull request."):
        assert QWEN in skills_for(text, None), text
    for text in ("How's it going?", "Is it done yet?", "Stop it.", "Did the tests pass?"):
        assert QWEN in skills_for(text, None, work=True) and QWEN not in skills_for(text, None), text
    assert QWEN not in skills_for("What's the weather like?", None, work=True)


def test_names_whisper_gets_wrong():
    for heard in ("Quinn code", "Queen Code", "Quen code", "gwen code", "Kwen-code", "Qwen code", "qwen coder"):
        assert hear_names(f"Open {heard}, please.") == "Open Qwen Code, please."
    for text in ("When code runs, wait.", "The queen is here.", "My friend Quinn codes."):
        assert hear_names(text) == text


def test_the_end_of_a_job_she_passed_on_is_told_once():
    gate = Gate(DONE)
    tools = box(gate)
    run(tools, "qwen_code_status")
    assert tools.work.ended() is None  # work she didn't pass on
    run(tools, "ask_qwen_code", request="Fix the clock")
    assert tools.work.ended() is None
    tools.work.report()
    tools.work.report()
    assert (tools.work.ended()["n"], tools.work.ended()["said"], tools.work.ended()["tests"]) == (1, "Fixed it.", "passed")
    run(tools, "ask_qwen_code", request="More")
    gate.report = {**DONE, "state": "stopped"}
    tools.work.report()
    assert (tools.work.ended()["n"], tools.work.ended()["state"]) == (2, "stopped")


def test_a_job_for_the_web_is_told_how_to_search():
    gate = Gate()
    run(box(gate), "ask_qwen_code", request="Search the web for the newest Python")
    run(box(gate), "ask_qwen_code", request="Fix the clock")
    assert "duckduckgo.com" in gate.seen[0][1] and gate.seen[1][1] == "Fix the clock"
