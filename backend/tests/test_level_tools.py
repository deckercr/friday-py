import json
from types import SimpleNamespace

import pytest

from app.llm import ToolCall
from app.memory.voicelevels import Levels, LevelRow
from app.tools import ToolBox, ToolContext
from app.tools.levels import Proposal, check_change, level_tools
from app.voiceid import ShortVoice, VoiceMatch


class FakeLevels:
    def __init__(self):
        self.h = [0.50, 0.35]
        self.own = {}  # pid -> [strong, between]
        self.floors = {2: 0.30, 1: 0.30}
        self.averages = {2: 0.70, 1: 0.70}
        self.hfloor = 0.30
        self.inherit = []
        self.applied = []
        self.undone = []
        self.last = {}
        self.others = set()

    def household(self):
        return Levels(*self.h, own=False)

    def for_person(self, pid):
        if pid in self.own:
            return Levels(*self.own[pid], own=True)
        return Levels(*self.h, own=False)

    def inheriting(self):
        return self.inherit

    def floor(self, pid):
        return self.floors.get(pid)

    def household_floor(self):
        return self.hfloor

    def recent_average(self, pid):
        return self.averages.get(pid)

    def apply(self, scope, values, changed_by):
        self.applied.append((scope, values, changed_by))
        return 9

    def last_change(self, scope):
        return self.last.get(scope)

    def has_other_changes(self, scope, group):
        return scope in self.others

    def undo(self, group):
        self.undone.append(group)


def match(pid=2, score=0.78, level=0.50):
    return VoiceMatch("scored", 3.0, "yeti", best_person_id=pid, best_name="X", best_score=score,
                      strong_level=level, between_level=0.35)


class Clock:
    t = 0.0

    def __call__(self):
        return self.t


@pytest.fixture
def lv():
    return FakeLevels()


def run(tool_list, name, args, speaker, session, **kw):
    box = ToolBox(tool_list)
    ctx = ToolContext(speaker=lambda: speaker, session=session, **kw)
    return box.run_with_status(ToolCall("c", name, json.dumps(args)), ctx)


def test_step_limit(lv):
    assert "0.05" in check_change(lv, 2, "strong", 0.42)


def test_ceiling(lv):
    lv.own[2] = [0.95, 0.35]
    lv.averages[2] = 0.99
    assert check_change(lv, 2, "strong", 0.95) is None
    assert "0.95" in check_change(lv, 2, "strong", 0.96)


def test_gap(lv):
    lv.own[2] = [0.50, 0.47]
    assert "above the in-between" in check_change(lv, 2, "between", 0.48)
    assert check_change(lv, 2, "between", 0.45) is None


def test_lowering_without_floor_refused_below_the_start(lv):
    lv.floors[2] = None
    assert "starting 0.50" in check_change(lv, 2, "strong", 0.45)


def test_without_floor_a_raised_level_may_come_back_to_its_start(lv):
    lv.own[2] = [0.51, 0.35]
    lv.floors[2] = None
    assert check_change(lv, 2, "strong", 0.50) is None
    assert "starting 0.50" in check_change(lv, 2, "strong", 0.49)


def test_lowering_respects_floor(lv):
    lv.floors[2] = 0.40
    assert check_change(lv, 2, "strong", 0.45) is None
    lv.floors[2] = 0.41
    assert check_change(lv, 2, "strong", 0.45) is not None


def test_raise_capped_by_recent_average(lv):
    lv.averages[2] = 0.58
    assert check_change(lv, 2, "strong", 0.53) is None
    assert check_change(lv, 2, "strong", 0.55) is not None
    lv.averages[2] = None
    assert check_change(lv, 2, "strong", 0.53) is not None


def test_household_checked_against_each_inheritor(lv):
    lv.inherit = [1, 2]
    lv.floors = {1: 0.30, 2: 0.42}
    assert check_change(lv, None, "strong", 0.45) is not None
    lv.floors[2] = 0.30
    assert check_change(lv, None, "strong", 0.45) is None


def test_household_without_inheritors_uses_household_floor(lv):
    lv.hfloor = None
    assert check_change(lv, None, "strong", 0.45) is not None
    lv.hfloor = 0.30
    assert check_change(lv, None, "strong", 0.45) is None


def make(lv, turn=1):
    clock = Clock()
    session = SimpleNamespace(pending=None, turn_no=turn)
    return level_tools(lv, clock=clock), session, clock


def propose(tools, session, speaker, **args):
    args.setdefault("level", "strong")
    args.setdefault("value", 0.45)
    return run(tools, "propose_match_level", args, speaker, session)


def test_propose_mine_stores_pending_and_replaces_earlier(lv):
    tools, session, _ = make(lv)
    text, status = propose(tools, session, match())
    assert status == "ok" and "0.50 to 0.45" in text and "id p1" in text
    first = session.pending
    propose(tools, session, match(), value=0.46)
    assert session.pending.id == "p2" and session.pending != first


def test_propose_needs_known_voice(lv):
    tools, session, _ = make(lv)
    text, status = propose(tools, session, match(score=0.2))
    assert status == "error" and "couldn't confirm" in text and session.pending is None


def test_household_needs_admin(lv):
    tools, session, _ = make(lv)
    text, status = propose(tools, session, match(pid=2), scope="household")
    assert "Only the admin" in text and session.pending is None
    lv.inherit = [2]
    text, status = propose(tools, session, match(pid=1), scope="household")
    assert status == "ok" and session.pending.scope_person_id is None


def confirm(tools, session, speaker, pid="p1"):
    return run(tools, "confirm_match_level", {"id": pid}, speaker, session)


def test_confirm_same_turn_refused(lv):
    tools, session, _ = make(lv)
    propose(tools, session, match())
    text, status = confirm(tools, session, match())
    assert "next turn" in text and not lv.applied


def test_confirm_after_two_minutes_refused(lv):
    tools, session, clock = make(lv)
    propose(tools, session, match())
    session.turn_no = 2
    clock.t = 121
    text, _ = confirm(tools, session, match())
    assert "expired" in text and not lv.applied


def test_confirm_by_someone_else_refused(lv):
    tools, session, _ = make(lv)
    propose(tools, session, match(pid=2))
    session.turn_no = 2
    text, _ = confirm(tools, session, match(pid=1))
    assert "Only that person can confirm" in text and not lv.applied


def test_confirm_rechecks_limits_now(lv):
    tools, session, _ = make(lv)
    propose(tools, session, match())
    session.turn_no = 2
    lv.floors[2] = 0.44
    text, status = confirm(tools, session, match())
    assert status == "error" and not lv.applied


def test_confirm_mine_writes_both_levels(lv):
    tools, session, _ = make(lv)
    propose(tools, session, match())
    session.turn_no = 2
    text, status = confirm(tools, session, match())
    assert status == "ok"
    assert lv.applied == [(2, {"strong": 0.45, "between": 0.35}, 2)]
    assert session.pending is None


def test_confirm_household_writes_one_level_as_admin(lv):
    lv.inherit = [2]
    tools, session, _ = make(lv)
    propose(tools, session, match(pid=1), scope="household")
    session.turn_no = 2
    confirm(tools, session, match(pid=1))
    assert lv.applied == [(None, {"strong": 0.45}, 1)]


def test_confirm_respects_commit_point(lv):
    tools, session, _ = make(lv)
    propose(tools, session, match())
    session.turn_no = 2
    box = ToolBox(tools)
    # a stopped turn: may_write is replaced by the box, so call the handler directly
    handler = box.get("confirm_match_level").handler
    from app.tools import ToolFailed
    with pytest.raises(ToolFailed):
        handler({"id": "p1"}, ToolContext(speaker=lambda: match(), session=session,
                                          may_write=lambda: False))
    assert not lv.applied


def test_undo_checks_voice_against_level_before_change(lv):
    lv.own[2] = [0.55, 0.35]
    lv.others.add(2)
    lv.last[2] = [LevelRow("strong", 0.50, 0.55, 7), LevelRow("between", 0.35, 0.35, 7)]
    lv.floors[2] = None  # no floor yet: a raise can still be walked back to the start
    tools, session, _ = make(lv)
    text, status = run(tools, "undo_match_level", {}, match(score=0.52, level=0.55), session)
    assert status == "ok" and lv.undone == [7], text


def test_undo_refused_for_a_voice_below_both_levels(lv):
    lv.own[2] = [0.55, 0.35]
    lv.others.add(2)
    lv.last[2] = [LevelRow("strong", 0.50, 0.55, 7)]
    tools, session, _ = make(lv)
    text, status = run(tools, "undo_match_level", {}, match(score=0.40), session)
    assert status == "error" and not lv.undone


def test_undo_refused_when_old_value_now_breaks_floor(lv):
    lv.own[2] = [0.55, 0.35]
    lv.others.add(2)
    lv.last[2] = [LevelRow("strong", 0.50, 0.55, 7)]
    lv.floors[2] = 0.48
    tools, session, _ = make(lv)
    text, status = run(tools, "undo_match_level", {}, match(score=0.7), session)
    assert status == "error" and not lv.undone


def test_undo_nothing_to_undo(lv):
    tools, session, _ = make(lv)
    text, status = run(tools, "undo_match_level", {}, match(), session)
    assert "no level change" in text


def test_proposal_is_a_frozen_value():
    p = Proposal("p1", 2, "strong", 0.45, 0.5, 1, 0.0)
    with pytest.raises(Exception):
        p.value = 1


def first_change_then_household_moved(lv, household_strong):
    lv.own[2] = [0.55, 0.35]
    lv.h = [household_strong, 0.35]
    lv.last[2] = [LevelRow("strong", 0.50, 0.55, 7), LevelRow("between", 0.35, 0.35, 7)]


def test_undo_of_first_own_change_goes_to_current_household(lv):
    first_change_then_household_moved(lv, 0.45)
    lv.floors[2] = 0.30
    tools, session, _ = make(lv)
    text, status = run(tools, "undo_match_level", {}, match(score=0.7), session)
    assert status == "ok" and "back to 0.45" in text and lv.undone == [7]


def test_undo_of_first_own_change_refused_when_household_breaks_floor(lv):
    first_change_then_household_moved(lv, 0.45)
    lv.floors[2] = 0.42
    tools, session, _ = make(lv)
    text, status = run(tools, "undo_match_level", {}, match(score=0.7), session)
    assert status == "error" and not lv.undone


def test_household_undo_bar_uses_admins_own_strong(lv):
    lv.h = [0.45, 0.35]
    lv.own[1] = [0.60, 0.35]
    lv.last[None] = [LevelRow("strong", 0.40, 0.45, 8)]
    lv.inherit = [2]
    tools, session, _ = make(lv)
    text, status = run(tools, "undo_match_level", {"scope": "household"}, match(pid=1, score=0.40), session)
    assert status == "error" and not lv.undone


def test_confirm_refused_when_household_default_moved_for_an_inheritor(lv):
    lv.inherit = [2]
    tools, session, _ = make(lv)
    propose(tools, session, match(pid=1), scope="household")
    session.turn_no = 2
    lv.h = [0.55, 0.35]  # the default moved: 0.45 is now a 0.10 step
    text, status = confirm(tools, session, match(pid=1))
    assert status == "error" and "0.05" in text and not lv.applied


def test_undo_refused_on_the_gap(lv):
    lv.own[2] = [0.50, 0.35]
    lv.others.add(2)
    lv.last[2] = [LevelRow("between", 0.47, 0.35, 7)]  # putting it back breaks strong >= between + 0.05
    tools, session, _ = make(lv)
    text, status = run(tools, "undo_match_level", {}, match(score=0.7), session)
    assert status == "error" and "above in-between" in text and not lv.undone


def test_confirm_ignores_a_guessed_id(lv):
    tools, session, _ = make(lv)
    propose(tools, session, match())
    session.turn_no = 2
    text, status = confirm(tools, session, match(), pid="pending")
    assert status == "ok" and lv.applied


def test_confirm_with_nothing_waiting_refused(lv):
    tools, session, _ = make(lv)
    text, status = confirm(tools, session, match(), pid="p1")
    assert status == "error" and "no change has been proposed" in text and not lv.applied


def test_confirm_without_an_id_confirms_the_waiting_proposal(lv):
    # Tool results stay within one turn, so on the next turn she may not know the id.
    tools, session, _ = make(lv)
    propose(tools, session, match())
    session.turn_no = 2
    text, status = run(tools, "confirm_match_level", {}, match(), session)
    assert status == "ok" and lv.applied


def _too_short():
    return VoiceMatch("too_short", 1.2, "yeti")


def test_a_too_short_yes_confirms_with_the_previous_turns_voice(lv):
    tools, session, _ = make(lv)
    propose(tools, session, match())
    session.turn_no = 2
    session.previous_voice = lambda within: match() if within == 120 else None
    text, status = run(tools, "confirm_match_level", {}, _too_short(), session)
    assert status == "ok" and lv.applied


def test_a_too_short_yes_with_no_recent_voice_is_refused(lv):
    tools, session, _ = make(lv)
    propose(tools, session, match())
    session.turn_no = 2
    session.previous_voice = lambda within: None
    text, status = run(tools, "confirm_match_level", {}, _too_short(), session)
    assert status == "error" and not lv.applied


def test_a_too_short_yes_after_someone_elses_voice_is_refused(lv):
    tools, session, _ = make(lv)
    propose(tools, session, match())
    session.turn_no = 2
    session.previous_voice = lambda within: match(pid=3)
    text, status = run(tools, "confirm_match_level", {}, _too_short(), session)
    assert status == "error" and not lv.applied


def test_a_scored_unknown_voice_never_falls_back(lv):
    tools, session, _ = make(lv)
    propose(tools, session, match())
    session.turn_no = 2
    session.previous_voice = lambda within: match()
    text, status = run(tools, "confirm_match_level", {}, match(score=0.20), session)
    assert status == "error" and not lv.applied


def test_a_too_short_undo_uses_the_previous_turns_voice(lv):
    lv.own[2] = [0.55, 0.35]
    lv.others.add(2)
    lv.last[2] = [LevelRow("strong", 0.50, 0.55, 7), LevelRow("between", 0.35, 0.35, 7)]
    lv.floors[2] = 0.30
    tools, session, _ = make(lv)
    session.previous_voice = lambda within: match(score=0.78)
    text, status = run(tools, "undo_match_level", {}, _too_short(), session)
    assert status == "ok", text
    session.previous_voice = lambda within: None
    lv.last[2] = [LevelRow("strong", 0.50, 0.55, 8)]
    text, status = run(tools, "undo_match_level", {}, _too_short(), session)
    assert status == "error"


def test_a_too_short_propose_uses_the_previous_turns_voice(lv):
    tools, session, _ = make(lv)
    short = VoiceMatch("too_short", 0.8, "yeti")
    session.previous_voice = lambda within: match(score=0.74)
    text, status = run(tools, "propose_match_level", {"level": "strong", "value": 0.52}, short, session)
    assert status == "ok", text
    session.previous_voice = lambda within: None
    text, status = run(tools, "propose_match_level", {"level": "strong", "value": 0.52}, short, session)
    assert status != "ok"


def test_confirm_with_nothing_waiting_says_nothing_was_proposed(lv):
    tools, session, _ = make(lv)
    session.pending = None
    text, status = run(tools, "confirm_match_level", {}, match(), session)
    assert status != "ok" and "no change has been proposed" in text


def test_propose_reads_a_percent_as_a_fraction(lv, caplog):
    import logging
    tools, session, _ = make(lv)
    with caplog.at_level(logging.INFO, logger="app.tools.levels"):
        text, status = run(tools, "propose_match_level", {"level": "strong", "value": 51}, match(), session)
    assert status == "ok", text
    assert session.pending.value == pytest.approx(0.51)
    assert "propose_match_level asked: strong person 2 -> 0.51 (sent 51.0)" in caplog.text
    text, status = run(tools, "propose_match_level", {"level": "strong", "value": 60}, match(), session)
    assert status != "ok" and "0.05" in text  # the 5% step limit still applies after conversion


@pytest.mark.parametrize("tool", ["confirm_match_level", "undo_match_level"])
def test_someone_elses_short_yes_never_uses_the_previous_voice(lv, tool):
    tools, session, _ = make(lv)
    propose(tools, session, match())
    session.turn_no = 2
    session.previous_voice = lambda within: match()
    theirs = VoiceMatch("too_short", 0.8, "yeti", short=ShortVoice("other", 1, "Rick", 0.55, 0.8, False))
    text, status = run(tools, tool, {}, theirs, session)
    assert status == "error" and "couldn't confirm" in text and not lv.applied and not lv.undone
