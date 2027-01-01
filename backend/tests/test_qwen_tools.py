import json
import time

import httpx
import pytest

from app.identity import BETWEEN, STRONG, TurnIdentity
from app.llm import ToolCall
from app.skills import QWEN, skills_for
from app.server import VoiceSession, awaits_yes, forced_tool
from app.stt import hear_names
from app.tools import ToolBox, ToolContext
from app.tools.qwen import (NOT_ALLOWED, QwenWork, about_reviews, agrees_to_pull, describe, describe_offer, facts, next_pass,
                            qwen_tools)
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
@pytest.mark.parametrize("name,args", [("ask_qwen_code", {"request": "x"}), ("open_qwen_code", {}), ("close_qwen_code", {}), ("new_qwen_session", {}),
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


def test_a_new_session_closes_the_old_one():
    gate, shown, backed = Gate(DONE, {"ok": True, "started": True}), [], []
    ctx = ToolContext(typed=True, window=shown.append, back=backed.append, asked="Start a new session")
    text, status = run(box(gate), "new_qwen_session", ctx)
    assert status == "ok" and gate.seen == [("/begin/fresh", "")] and shown == ["open"] and "qwen:new" in backed
    assert "they can resume it" in text and "only if they ask how" in text


def test_saying_the_old_session_can_be_resumed_is_no_claim():
    for said in ("The old one is closed, but you can resume it if you need to.", "You can resume the previous one any time."):
        assert began().check(said) is None, said


@pytest.mark.parametrize("asked,ended", [
    ("Start a new session", False), ("No, don't stop it", False), (None, False),
    ("Has it stopped? Start a new session.", False), ("Did you stop it? Start a new one.", False),
    ("Stop it and start a new one", True), ("Should I stop it? Start a new session.", False),
])
def test_a_new_session_never_ends_work_unasked(asked, ended):
    gate, truth = Gate(WORKING), pane()
    text, status = run(box(gate), "new_qwen_session", ToolContext(typed=True, asked=asked, back=truth.back))
    if ended:
        assert status == "ok" and gate.seen == [("/stop", ""), ("/begin/fresh", "")]
    else:
        assert status == "error" and gate.seen == [] and "should I stop it" in text
        assert truth.check("Qwen Code is still working on the clock.") is None
        assert truth.check("I've started a new session.") == "work"


def test_a_session_that_came_back_meanwhile_is_not_called_new():
    for started in (False, True):
        truth, tools = pane("new_qwen_session"), box(Gate(DONE, {"ok": True, "started": started}))
        text, status = run(tools, "new_qwen_session", ToolContext(typed=True, back=truth.back, asked="Start a new session"))
        assert status == "ok" and ("not a new one" in text) is not started
        assert truth.check("I've started a new session.") == (None if started else "work")
        assert "started" not in tools.get("new_qwen_session").note  # shown either way


def test_never_mind_lets_the_job_go_only_before_an_order():
    hers = "It's still working. Should I stop it and start a new session?"
    for said, ended in (("Never mind that job. Start a new Qwen Code session.", True), ("Never mind that, start over with a new one", True),
                        ("Never mind.", False), ("Start a new session. Never mind.", False), ("Never mind, don't start a new one.", False),
                        ("Never stop it. Start a new session.", False)):
        gate = Gate(WORKING, {"ok": True, "started": True})
        status = run(box(gate), "new_qwen_session", ToolContext(typed=True, said=said, asked=f"{said} {hers}"))[1]
        assert (status, bool(gate.seen)) == (("ok", True) if ended else ("error", False)), said


def test_her_own_not_refuses_nothing():
    gate = Gate(WORKING, {"ok": True, "started": True})
    hers = "Qwen Code has not finished. Should I stop it and start a new session?"
    assert run(box(gate), "new_qwen_session", ToolContext(typed=True, said="Yes.", asked="Yes. " + hers))[1] == "ok"
    assert run(box(gate), "new_qwen_session", ToolContext(typed=True, said="No.", asked="No. " + hers))[1] == "error"


def test_a_yes_to_her_question_stops_it():
    gate = Gate()
    hers = "Should I stop it?"
    assert run(box(gate), "stop_qwen_code", ToolContext(typed=True, said="Yes.", asked="Yes. " + hers))[1] == "ok"
    assert run(box(gate), "stop_qwen_code", ToolContext(typed=True, said=hers, asked=hers))[1] == "error"
    for said in ("No, leave it.", "Yes, don't stop it."):
        gate = Gate()
        assert run(box(gate), "stop_qwen_code", ToolContext(typed=True, said=said, asked=f"{said} {hers}"))[1] == "error"
        assert gate.seen == [], said


def test_a_report_from_the_session_before_is_not_kept():
    work = QwenWork(request=lambda method, path, words="": (work.fresh(), DONE)[1])
    work.report()
    assert work.latest() is None


SEEN = {"ok": True, "offer": "abc", "title": "Say it once", "branch": "friday/x", "fits": True, "walls": [], "account": True,
        "files": [{"path": "clock.py", "what": "changed", "added": 2, "removed": 1}]}
OPENED = {"ok": True, "number": 40, "url": "https://github.test/40", "updated": False}


class PullGate(Gate):
    def __init__(self, seen=SEEN, report=DONE):
        super().__init__(report)
        self.told = {"/pull/look": seen, "/pull/open": OPENED}

    def __call__(self, method, path, words=""):
        self.answer = self.told.get(path)
        return super().__call__(method, path, words)


def offer(gate, now=lambda: 0.0, **about):
    """The tools, and a way to call them on a given turn."""
    work = QwenWork(request=gate)
    work.follow = lambda: None
    tools, session, truth = ToolBox(qwen_tools(work, clock=now), work=work), VoiceSession(), pane()

    def call(name, said="Yes.", turn=1, typed=True, **args):
        session.turn_no = turn
        return run(tools, name, ToolContext(typed=typed, session=session, said=said, back=truth.back, **about), **args)
    return call, session, truth


def test_a_pull_request_is_opened_only_after_a_yes_on_a_later_turn():
    gate = PullGate()
    call, session, truth = offer(gate)
    assert call("open_pull_request")[1] == "error" and gate.seen == []
    text, status = call("propose_changes", said="Yes, open a pull request.", title="Say it once", summary="It said it twice.")
    assert status == "ok" and "Nothing is sent yet" in text and "clock.py (changed, 2 lines added, 1 removed)" in text and "should I open" in text
    assert call("open_pull_request")[1] == "error"  # the same turn
    for words in ("No.", "What does it change?", "Don't open it", "", "Okay, cancel it.", "Yes, but wait.", "Yes, if the tests pass.", "Okay, later.",
                  "Yes, open Qwen Code.", "Open a new Qwen Code session.", "Send my mom a note.", "Okay, take out notes.txt.", "Sure, open it when it's done."):
        assert call("open_pull_request", said=words, turn=2)[1] == "error"
    assert [path for path, _ in gate.seen] == ["/pull/look"] and truth.check("I've opened the pull request.") == "work"
    text, status = call("open_pull_request", turn=3)
    assert status == "ok" and "Pull request 40 is open" in text and json.loads(gate.seen[-1][1]) == {"offer": "abc"}
    assert truth.check("I've opened the pull request.") is None and truth.check("It has been merged.") == "work"
    assert call("open_pull_request", turn=4)[1] == "error"  # once


def test_a_yes_to_something_else_opens_nothing():
    gate = PullGate()
    call = offer(gate, hers="It may rain. Should I set a reminder?")[0]
    call("propose_changes", title="t", summary="s")
    assert call("open_pull_request", turn=2)[1] == "error"
    assert call("open_pull_request", said="Open the pull request.", turn=3)[1] == "ok"


@pytest.mark.parametrize("words", ["Yes.", "Yeah, go ahead.", "Okay, open it please.", "Sure, that sounds good.", "Yes, Friday, do it.", "Looks good, send it.",
                                   "Can you open the pull request?", "Yes, submit the PR and tell me the number."])
def test_ways_to_agree(words):
    assert agrees_to_pull(words, "Should I open the pull request?")


@pytest.mark.parametrize("hers", [
    "Want me to open the pull request, and should I leave notes.txt out of it?", "Should I open the pull request or keep it for now?",
    "Should I take the notes out before I open the pull request?"])
def test_a_yes_to_two_things_is_not_clear(hers):
    assert not agrees_to_pull("Yes.", hers) and agrees_to_pull("Open the pull request.", hers)


def test_a_file_named_beforehand_leaves_the_yes_clear():
    assert agrees_to_pull("Yes.", "It also changes notes.txt, which Qwen Code can take out first. Should I open the pull request?")


def test_an_old_offer_and_unfinished_work_open_nothing():
    now = [0.0]
    gate = PullGate()
    call, session, _ = offer(gate, now=lambda: now[0])
    call("propose_changes", title="t", summary="s")
    now[0] = 601
    assert "too long ago" in call("open_pull_request", turn=2)[0] and session.pending_pull is None
    gate = PullGate(report=WORKING)
    assert "still working" in offer(gate)[0]("propose_changes", title="t", summary="s")[0] and gate.seen == []


def test_a_draft_cannot_agree_to_its_own_offer():
    call, session, _ = offer(PullGate(), draft=True)
    session.committed_this_turn = False
    call("propose_changes", title="t", summary="s", turn=1)
    assert call("open_pull_request", turn=2)[1] == "error" and call("open_pull_request", turn=3)[1] == "ok"


def test_only_the_admin_may_offer_or_open():
    gate = PullGate()
    call = offer(gate, identity=lambda: TurnIdentity(4, STRONG, "x", True, "scored"))[0]
    assert call("propose_changes", typed=False, title="t", summary="s") == (NOT_ALLOWED, "error")
    assert call("open_pull_request", typed=False) == (NOT_ALLOWED, "error") and gate.seen == []


def test_what_the_user_must_know_before_agreeing():
    text = describe_offer({**SEEN, "walls": ["deploy/x"], "fits": False})
    assert "Warn the user" in text and "deploy/x" in text and "conflicts" in text
    text = describe_offer({**SEEN, "account": False})
    assert "no GitHub account" in text and "should I open" not in text


@pytest.mark.parametrize("said,last,forced", [
    ("Yes.", "It changes one file. Should I open the pull request?", True), ("Go ahead.", "Should I open the pull request?", True),
    ("Open the pull request.", "It's sunny.", True), ("Yes, open it.", "Should I open the pull request?", True),
    ("Yes.", "Is it warm there?", False), ("No, don't open it.", "Should I open the pull request?", False),
    ("Open a new Qwen Code session.", "Should I open the pull request?", False), ("Open Qwen Code.", "Should I open the pull request?", False),
    ("Send my mom a note.", "Should I open the pull request?", False), ("What's in the pull request?", "Should I open the pull request?", False), ("Why open a pull request?", "", False),
])
def test_a_plain_yes_opens_it_and_nothing_else_does(said, last, forced):
    session = VoiceSession()
    assert forced_tool(said, session, last, work=True) != "open_pull_request"  # nothing waits
    session.pending_pull = ("abc", 1, time.monotonic())
    assert (forced_tool(said, session, last, work=True) == "open_pull_request") is forced
    assert awaits_yes(session) == "yes" and forced_tool(said, session, last, work=False) != "open_pull_request"


def test_opening_one_is_said_only_when_it_happens():
    truth = pane(about=False)
    assert truth.check("I'm opening the pull request now.") is None  # it may be about to
    assert pane().check("Opened the pull request.") == "work"
    done = pane()
    done.back("qwen:pr")
    assert done.check("Opened the pull request.") is None and done.check("Done. Opened.") == "work"
    truth.tried("open_pull_request")
    assert truth.check("Should I open the pull request?") is None


def test_an_old_session_is_not_called_new():
    backed = []
    ctx = ToolContext(typed=True, back=backed.append)
    assert "not a new one" in run(box(Gate()), "open_qwen_code", ctx)[0] and "qwen:new" not in backed
    run(box(Gate(answer={"ok": True, "started": True})), "open_qwen_code", ctx)
    assert "qwen:new" in backed


def began():
    truth = pane("new_qwen_session")
    truth.back("qwen:new")
    return truth


@pytest.mark.parametrize("text", [
    "I've started a new session.", "I've opened a fresh Qwen Code session.", "It's a clean slate.", "The new session is ready.", "You're starting fresh.",
    "New session, clean slate.", "Done — fresh session.", "Clean slate.", "Okay, new Qwen Code session's open."])
def test_a_new_session_is_claimed_only_when_there_is_one(text):
    assert pane("open_qwen_code").check(text) == "work"
    assert began().check(text) is None and pane("new_qwen_session").check(text) == "work"
    assert pane("open_qwen_code").check("It's the same session, not a new one.") is None
    assert pane("new_qwen_session").check("Qwen Code is open.") is None


@pytest.mark.parametrize("text", [
    "A new session is a good idea.", "Want me to start a fresh one?", "New sessions start empty.", "A clean slate would help.",
    "New session, or keep this one?", "If you want a clean slate, say so."])
def test_speaking_of_a_new_session_claims_none(text):
    assert pane("qwen_code_status").check(text) is None


def test_a_new_file_in_the_session_is_not_a_new_session():
    truth = pane()
    truth.back("qwen:worked")
    assert truth.check("Qwen Code created a new file in the session.") is None
    assert began().check("I've started a new Qwen Code session.") is None
    assert pane("new_qwen_session").check("I've started a new job in Qwen Code.") == "work"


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
    assert tools.lookups() == [] and len(tools.schemas(typed=True)) == 8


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


class Jobs(Gate):
    """Numbers what it is given, as the box does."""

    def __init__(self):
        super().__init__({**DONE, "jobs": []})

    def __call__(self, method, path, words=""):
        answer = super().__call__(method, path, words)
        if path == "/ask":
            self.report = {**self.report, "jobs": [*self.report["jobs"], {"id": f"j{len(self.seen)}", "state": "waiting", "asked": words}]}
            return {**answer, "job": f"j{len(self.seen)}"}
        return answer

    def ends(self, n, state="done", **more):
        jobs = [dict(j) for j in self.report["jobs"]]
        jobs[n].update(state=state, **more)
        self.report = {**self.report, "jobs": jobs}


def test_each_job_she_passed_on_gets_its_own_note():
    gate = Jobs()
    tools = box(gate)
    run(tools, "qwen_code_status")
    assert tools.work.ended() == []  # work she didn't pass on
    run(tools, "ask_qwen_code", request="A")
    run(tools, "ask_qwen_code", request="B")
    tools.work.report()
    assert tools.work.ended() == []  # the report still tells of the job before
    gate.ends(0, said="A is done.", tests="passed")
    gate.ends(1, "stopped")
    for _ in range(2):
        tools.work.report()
    first, second = tools.work.ended()
    assert (first["asked"], first["said"], first["tests"], second["asked"], second["state"]) == ("A", "A is done.", "passed", "B", "stopped")
    assert first["n"] < second["n"]
    run(tools, "ask_qwen_code", request="C")
    gate.report = {**gate.report, "jobs": []}  # a new session was started over it
    tools.work.report()
    assert (tools.work.ended()[-1]["asked"], tools.work.ended()[-1]["state"]) == ("C", "stopped")


def test_a_report_from_before_a_new_job_changes_nothing():
    work = QwenWork(request=lambda method, path, words="": (work.given("B", "b"), {**DONE, "jobs": []})[1])
    work.follow = lambda: None
    work.report()
    assert "still working" in work.line() and work.ended() == []


def test_a_job_given_as_the_last_one_ends_is_followed_too(monkeypatch):
    monkeypatch.setattr("app.tools.qwen.FOLLOW_SECONDS", 0.01)
    gate = Jobs()
    work = QwenWork(request=gate)
    for n in range(5):
        work.given(str(n), work.tell("/ask", str(n))["job"])
        gate.ends(n)
        deadline = time.monotonic() + 3
        while len(work.ended()) <= n and time.monotonic() < deadline:
            time.sleep(0.002)
    assert [j["asked"] for j in work.ended()] == list("01234")


def test_a_job_given_as_the_follower_gives_up_is_still_followed(monkeypatch):
    monkeypatch.setattr("app.tools.qwen.FOLLOW_SECONDS", 0.01)
    gate, asks = Jobs(), []

    def request(method, path, words=""):
        if path == "/report":
            asks.append(path)
            if len(asks) == 3:  # the third miss, with a new job passed on during it
                work.given("B", gate("POST", "/ask", "B")["job"])
                gate.ends(0)
            if len(asks) <= 3:
                raise OSError("down")
        return gate(method, path, words)

    work = QwenWork(request=request)
    work.given("A")
    deadline = time.monotonic() + 3
    while not work.ended() and time.monotonic() < deadline:
        time.sleep(0.005)
    assert [j["asked"] for j in work.ended()] == ["B"]


def test_everyone_counting_as_the_admin_is_not_enough():
    gate = Gate()
    nobody_enrolled = ToolContext(identity=lambda: TurnIdentity(1, STRONG, "x", True, "no_prints"))
    assert run(box(gate), "ask_qwen_code", nobody_enrolled, request="x") == (NOT_ALLOWED, "error") and gate.seen == []


@pytest.mark.parametrize("asked,stops", [
    ("Has it stopped?", False), ("Why did it stop?", False), ("Is it done? If not, stop it.", True), ("Is it done? Stop it.", True), ("Can you stop it?", True),
    ("Can you close Qwen Code while it's still running?", False), ("The endpoint is broken", False),
    ("Stop it.", True), ("Cancel that job", True), ("Never mind", True), ("end it", True), (None, True),
    ("Don't stop it.", False), ("Please don\u2019t stop the job.", False), ("I don't want you to stop Qwen Code.", False), ("Never stop the job.", False),
    ("Don't stop Qwen Code, it's almost done.", False), ("Do not cancel it.", False), ("No, don't stop it.", False), ("I didn't ask you to stop it.", False),
    ("Don't stop or cancel it.", False), ("Don't let it stop.", False),
    ("No, stop it.", True), ("No no, cancel that.", True), ("Stop it, I don't need it any more.", True), ("Stop it, it's not working.", True),
    ("That's not what I meant, stop it.", True), ("Never mind, stop it.", True), ("Don't wait, cancel the job.", True), ("If it's not done stop it.", True),
    ("Don't stop the job. Actually, stop it.", True),
])
def test_work_is_stopped_only_when_asked(asked, stops):
    gate = Gate()
    status = run(box(gate), "stop_qwen_code", ToolContext(typed=True, asked=asked))[1]
    assert (status == "ok") is stops and (gate.seen == [("/stop", "")]) is stops


def pane(*ran, about=True):
    truth = TruthCheck([])
    truth.about_work = truth.about_pane = about
    for tool in ran:
        truth.tried(tool)
        truth.ran(tool)
    truth.back("qwen:session")
    return truth


@pytest.mark.parametrize("text,tool", [
    ("It's open and continuing the same session.", "open_qwen_code"), ("Qwen Code is open now.", "open_qwen_code"),
    ("Closed.", "close_qwen_code"), ("Done, Qwen Code is closed.", "close_qwen_code"), ("I've closed it.", "close_qwen_code"),
    ("I've stopped Qwen Code.", "stop_qwen_code"), ("It's been stopped.", "stop_qwen_code"),
])
def test_what_happened_to_the_pane_needs_its_own_tool(text, tool):
    assert pane().check(text) == "work"
    assert pane(tool).check(text) is None
    other = "close_qwen_code" if tool != "close_qwen_code" else "open_qwen_code"
    assert pane(other).check(text) == "work"


def test_an_earlier_job_does_not_make_a_new_one_asked():
    truth = pane()
    truth.back("qwen:asked")
    assert truth.check("I've asked Qwen Code to add a test.") == "work"
    assert truth.check("I asked Qwen Code to add a test earlier.") is None
    assert pane("ask_qwen_code").check("I've asked Qwen Code to add a test.") is None


@pytest.mark.parametrize("text,kind", [
    ("Yes, it's done.", "work"), ("It has finished.", "work"), ("It isn't done yet.", None), ("It's not done yet.", None),
    ("I'll tell you when it's done.", None), ("You'll get a note once it's finished.", None),
])
def test_its_done_after_a_look_needs_a_job_that_ended(text, kind):
    looked = pane("qwen_code_status")
    for fact in facts(WORKING):
        looked.back(fact)
    assert looked.check(text) == kind
    looked.back("qwen:done")
    assert looked.check(text) is None
    assert pane("close_qwen_code").check(text) is None


def test_other_things_may_be_open():
    assert pane(about=False).check("It's open until nine.") is None
    looked = pane()
    looked.back("seen:open")
    assert looked.check("Qwen Code is open.") is None


@pytest.mark.parametrize("text", ["I can confirm the tests pass.", "No worries, the tests pass.", "It didn't take long, and the job is done."])
def test_a_word_elsewhere_excuses_no_claim(text):
    assert pane().check(text) == ("work")


@pytest.mark.parametrize("text,tool", [
    ("Closing it now.", "close_qwen_code"), ("Opening Qwen Code now.", "open_qwen_code"), ("Opening it and picking up where it left off.", "open_qwen_code"),
    ("Let me close it.", "close_qwen_code"), ("I'll hand that to Qwen Code.", "ask_qwen_code"), ("Stopping it first, then closing the pane.", "close_qwen_code"),
    ("Starting a new session now.", "new_qwen_session"), ("Want me to start a new session?", None), ("Want me to close it?", None), ("If you like, I'll open it.", None), ("Open it with the Qwen button.", None),
    ("I'll tell you when Qwen Code is done.", None), ("What should it work on?", None),
])
def test_what_she_says_she_is_doing(text, tool):
    assert pane().promised([text]) == tool
    if tool:
        assert pane(tool).promised([text]) != tool
    assert pane(about=False).promised(["Closing it now."]) is None


def test_a_job_for_the_web_is_told_how_to_search():
    gate = Gate()
    run(box(gate), "ask_qwen_code", request="Search the web for the newest Python")
    run(box(gate), "ask_qwen_code", request="Fix the clock")
    assert "duckduckgo.com" in gate.seen[0][1] and gate.seen[1][1] == "Fix the clock"


USED = {**DONE, "asked": "Review section 4"}
UNUSED = {**DONE, "state": "idle", "asked": "", "said": "", "steps": [], "count": 0, "tests": None}
CLOSED = {**USED, "session": False}
PASS = "Follow the review plan and do the second pass that disproves the findings of section 5."


@pytest.mark.parametrize("report,seen,says", [
    (USED, [("/begin/fresh", ""), ("/ask", PASS)], "in a new session"),
    (UNUSED, [("/ask", PASS)], "still unused"),
    (CLOSED, [("/ask", PASS)], "in a new session")])
def test_a_review_pass_gets_a_session_nothing_was_asked_in(report, seen, says):
    gate, shown, truth = Gate(report, {"ok": True, "started": report is not UNUSED}), [], pane("ask_qwen_code")
    text, status = run(box(gate), "ask_qwen_code", ToolContext(typed=True, window=shown.append, back=truth.back), request=PASS)
    assert status == "ok" and gate.seen == seen and says in text
    assert shown == ([] if report is UNUSED else ["refresh"])
    assert truth.check("I've started a new session.") == ("work" if report is UNUSED else None)


@pytest.mark.parametrize("request_,said,new", [
    ("Start a code review of section 5 of the review plan.", None, True),
    ("Review section five.", None, True),
    ("Follow the review plan in your folder and do the next section.", None, True),
    ("Check the instructions in the folder and run a second pass that disproves the findings of section 4. Don't fix anything.", None, True),
    ("Disprove section 5.", "Friday, disapprove section five", True),
    # Her words left it out, the user's hold it.
    ("Check the folder's instructions and start on it.", "Start the initial pass on section five", True),
    ("Tell Qwen Code to review section five.", None, True),
    ("Review section five.", "Friday, can you tell Qwen Code to review section five?", True),
    ("Tell me what the review of section five found.", None, False),
    ("Fix the findings from the second pass on section 5.", None, False),
    ("Tell me what the second pass on section 5 found.", None, False),
    ("Summarise the review of section 4.", None, False),
    ("Continue the second pass on section 5.", None, False),
    ("Do the second pass on section 5.", "Do the second pass on section five in the same session", False),
    ("Make a second pass over the function you just wrote.", None, False),
    ("Add a test for the clock section of the page.", None, False),
    ("Review what you just changed.", None, False)])
def test_which_jobs_are_review_passes(request_, said, new):
    gate = Gate(USED, {"ok": True, "started": True})
    run(box(gate), "ask_qwen_code", ToolContext(typed=True, said=said, asked=said), request=request_)
    assert (("/begin/fresh", "") in gate.seen) is new and gate.seen[-1] == ("/ask", request_)


@pytest.mark.parametrize("words,new", [
    ("Start another pass", True), ("Start the second pass.", True), ("Do the next review pass now.", True),
    ("Do another pass on the README", False), ("Make a second pass over that function", False)])
def test_a_pass_without_its_section_is_one_too(words, new):
    gate = Gate(USED, {"ok": True, "started": True})
    run(box(gate), "ask_qwen_code", ToolContext(typed=True, said=words, asked=words), request=words)
    assert (("/begin/fresh", "") in gate.seen) is new


def test_a_pass_waits_for_a_job_that_was_just_given():
    gate = Gate({**UNUSED, "jobs": [{"id": "a", "state": "waiting", "asked": "Fix the clock"}]})
    text, status = run(box(gate), "ask_qwen_code", request=PASS)
    assert status == "error" and gate.seen == [] and "Fix the clock" in text


@pytest.mark.parametrize("asked,ended", [
    ("No, stop it and review section five", True), ("Stop it, it's not working, and review section five", True),
    ("Stop it? No. Review section five later.", False), ("No, don't stop it, review section five", False),
    ("Stop it, but not now. Review section five.", False)])
def test_an_order_to_stop_holds_with_another_no_in_it(asked, ended):
    gate = Gate(WORKING, {"ok": True, "started": True})
    status = run(box(gate), "ask_qwen_code", ToolContext(typed=True, said=asked, asked=asked), request=PASS)[1]
    assert (status == "ok") is ended and (("/stop", "") in gate.seen) is ended


def test_a_review_pass_never_ends_work_unasked():
    gate, truth = Gate(WORKING, {"ok": True, "started": True}), pane("ask_qwen_code")
    text, status = run(box(gate), "ask_qwen_code", ToolContext(typed=True, asked="Start the second pass", back=truth.back), request=PASS)
    assert status == "error" and gate.seen == [] and "Fix the clock" in text and "Nothing was passed on" in text
    assert truth.check("Qwen Code is still working on the clock.") is None
    asked = "Stop it and start the second pass"
    assert run(box(gate), "ask_qwen_code", ToolContext(typed=True, said=asked, asked=asked), request=PASS)[1] == "ok"
    assert gate.seen == [("/stop", ""), ("/begin/fresh", ""), ("/ask", PASS)]


def test_a_pass_that_did_not_get_its_new_session_is_not_passed_on():
    gate = Gate(USED, {"ok": True, "started": False})
    text, status = run(box(gate), "ask_qwen_code", request=PASS)
    assert status == "error" and gate.seen == [("/begin/fresh", "")] and "Nothing was passed on" in text


def test_the_skill_leaves_the_new_session_to_the_tool():
    assert "gets a new session by itself" in QWEN.how_to


def test_saying_she_starts_a_new_session_for_a_pass_asks_for_no_other_tool():
    truth = pane("ask_qwen_code")
    truth.back("qwen:new")
    assert truth.promised(["I'm starting a new session for it."]) != "new_qwen_session"
    assert pane("ask_qwen_code").promised(["I'm starting a new session for it."]) == "new_qwen_session"


@pytest.mark.parametrize("words,loads", [
    ("Start the second pass on section five", True), ("Friday, start the initial pass on section 5.", True), ("Review section six", True),
    ("Disapprove section one", True), ("Do the next section of the review plan", True), ("Start the second pass", True),
    ("What's in the produce section?", False), ("I'll pass on dessert", False), ("Give me a review of that movie", False)])
def test_the_skill_loads_for_a_review_pass_without_qwen_named(words, loads):
    assert (QWEN in skills_for(words, None)) is loads


def reviews(first, checked, sections=10):
    return {"ok": True, "sections": sections, "first": first, "checked": checked}


FIVE = {str(n): True for n in range(1, 6)}
FOUR = {str(n): True for n in range(1, 5)}


class ReviewGate(Gate):
    def __init__(self, told, report=USED):
        super().__init__(report, {"ok": True, "started": True})
        self.told = told

    def __call__(self, method, path, words=""):
        if path == "/reviews":
            if isinstance(self.told, Exception):
                raise self.told
            return self.told
        return super().__call__(method, path, words)


@pytest.mark.parametrize("told,next_", [
    (reviews({}, {}), ("first", 1, False)), (reviews(FIVE, FOUR), ("second", 5, False)), (reviews(FIVE, FIVE), ("first", 6, False)),
    (reviews({**FIVE, "6": False}, FIVE), ("first", 6, True)), (reviews(FIVE, {**FOUR, "5": False}), ("second", 5, True)),
    (reviews(FIVE, FIVE, sections=5), None)])
def test_which_pass_comes_next(told, next_):
    assert next_pass(told) == next_


def work_with(told):
    return box(ReviewGate(told)).work


def test_she_is_told_which_pass_comes_next():
    line = work_with(reviews(FIVE, FOUR)).reviews_line()
    assert "second pass on section 5" in line and "sections 1, 2, 3, 4" in line
    assert "not finished" in work_with(reviews({**FIVE, "6": False}, FIVE)).reviews_line()
    assert "every section" in work_with(reviews(FIVE, FIVE, sections=5)).reviews_line()


@pytest.mark.parametrize("told", [OSError("no gate"), {"ok": False, "why": "x"}, {"ok": True}, {"ok": True, "sections": "ten", "first": [], "checked": 3}])
def test_no_word_of_the_reviews_is_no_line(told):
    assert work_with(told).reviews_line() is None


@pytest.mark.parametrize("words,added", [
    ("Run the second pass of the review plan: try to disprove its findings.", "This is the second pass on section 5."),
    ("Follow the review plan and do the next pass.", "This is the second pass on section 5."),
    ("Do the first pass of the review plan.", None),       # not what comes next: hers to sort out
    ("Do the second pass on section three.", None),
    ("Fix the findings of the review plan.", None)])
def test_a_pass_is_passed_on_with_its_section(words, added):
    gate = ReviewGate(reviews(FIVE, FOUR))
    _, status = run(box(gate), "ask_qwen_code", ToolContext(typed=True), request=words)
    asked = [w for path, w in gate.seen if path == "/ask"]
    assert status == "ok" and asked == [words if added is None else f"{words} {added}"]


@pytest.mark.parametrize("words,wants", [
    ("Start another pass in Qwen Code.", True), ("Start the next pass", True), ("Which section is next in the review?", True),
    ("Yes.", False), ("Ask Qwen Code to fix the clock", False)])
def test_when_the_reviews_are_looked_up(words, wants):
    assert about_reviews(words) is wants


@pytest.mark.parametrize("words,loads", [("Start another pass", True), ("Start the next pass", True), ("Which section is next in the review?", True),
                                         ("Which review comes next?", False), ("Take another pass at my email", False)])
def test_the_skill_loads_for_another_pass(words, loads):
    assert (QWEN in skills_for(words, None)) is loads


def test_the_next_pass_reaches_her_instructions():
    from fastapi.testclient import TestClient
    from tests.test_server import FakeLlm, FakeStt, FakeTts
    from app.server import create_app

    class Seeing(FakeLlm):
        def generate(self, history, *args, **kw):
            seen.append("\n".join(str(m.get("content")) for m in history if m["role"] == "system"))
            return super().generate(history, *args, **kw)

    seen = []
    app = create_app(FakeStt(), FakeTts(), Seeing(["Okay."]), None, tools=box(ReviewGate(reviews(FIVE, FOUR))))
    with TestClient(app).websocket_connect("/ws/session") as ws:
        for words in ("Start another pass in Qwen Code.", "What time is it?"):
            ws.send_text(json.dumps({"type": "text_turn", "text": words}))
            while "response_complete" not in (ws.receive().get("text") or ""):
                pass
    assert "Next is the second pass on section 5" in seen[0] and "Next is the second pass" not in seen[-1]
