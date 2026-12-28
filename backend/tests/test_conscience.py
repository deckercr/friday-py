import json
import threading
import time

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.conscience import Conscience, conscience_router, parse
from app.llm import LlmInterrupted


class Judge:
    def __init__(self, answer='{"verdict": "clear", "why": ""}'):
        self.answer, self.asked, self.go = answer, [], threading.Event()
        self.go.set()

    def complete(self, system, messages, max_tokens, should_stop=lambda: False):
        self.asked.append(messages[0]["content"])
        while not self.go.wait(0.01):
            if should_stop():
                raise LlmInterrupted("stopped")
        if isinstance(self.answer, Exception):
            raise self.answer
        return self.answer


def settled(conscience):
    deadline = time.monotonic() + 3
    while conscience.latest()["verdict"] == "checking" and time.monotonic() < deadline:
        time.sleep(0.01)
    return conscience.latest()


@pytest.mark.parametrize("answer,found", [
    ('{"verdict": "wrong", "why": "says it saved,\\n but nothing did"}', {"verdict": "wrong", "why": "says it saved, but nothing did"}),
    ('Sure: {"verdict": "unsure"}', {"verdict": "unsure", "why": ""}),
    ('{"verdict": "maybe"}', None), ("clear", None), ("", None), ("[1]", None), ('{"verdict": ["clear"]}', None),
])
def test_reading_the_verdict(answer, found):
    assert parse(answer) == found


def test_a_reply_is_judged_beside_what_she_was_given():
    judge = Judge('{"verdict": "wrong", "why": "no tool ran"}')
    c = Conscience(judge)
    turn = c.new_turn()
    c.judge(turn, "Save it", "Now: noon", "Saved!")
    assert settled(c) == {"turn": turn, "verdict": "wrong", "why": "no tool ran"}
    assert all(part in judge.asked[0] for part in ("Save it", "Now: noon", "Saved!"))
    app = FastAPI()
    app.include_router(conscience_router(c))
    assert TestClient(app).get("/api/conscience").json()["verdict"] == "wrong"


def test_the_next_turn_stops_it():
    judge = Judge()
    judge.go.clear()
    c = Conscience(judge)
    first = c.new_turn()
    c.judge(first, "a", "", "b")
    assert c.latest()["verdict"] == "checking"
    second = c.new_turn()
    assert settled(c) == {"turn": first, "verdict": "none", "why": ""}
    c.judge(first, "a", "", "late")  # an older turn's reply is not judged any more
    assert len(judge.asked) == 1
    judge.go.set()
    c.judge(second, "a", "", "b")
    assert settled(c)["turn"] == second


def test_no_verdict_when_it_fails_or_nothing_was_said():
    c = Conscience(Judge(RuntimeError("away")))
    c.judge(c.new_turn(), "a", "", "b")
    assert settled(c)["verdict"] == "none"
    quiet = Judge()
    c = Conscience(quiet)
    c.judge(c.new_turn(), "a", "", " ")
    assert quiet.asked == []


def test_a_long_history_keeps_its_newest_part():
    judge = Judge()
    c = Conscience(judge)
    c.judge(c.new_turn(), "a", "old" + "x" * 20000 + json.dumps("newest"), "b")
    settled(c)
    assert "newest" in judge.asked[0] and "old" not in judge.asked[0]
