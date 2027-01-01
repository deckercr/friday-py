"""Friday's conscience: after each answer, her own model looks at it again beside
what she was given, and says whether it can be trusted. It runs in the
background once the answer is out, and gives way to the next turn."""
import json
import logging
import threading

from fastapi import APIRouter

from app.llm import LlmInterrupted

GIVEN_CHARS = 9000
MAX_TOKENS = 80
VERDICTS = ("clear", "unsure", "wrong")
SYSTEM = """You check whether an assistant's reply can be trusted. You see what the user said, everything the assistant was given (notes, memories, tool results, the conversation so far), and its reply.
Pick one verdict:
"clear": everything it states is in what it was given, or is common knowledge, or it states no facts (greetings, opinions, questions, offers, creative or made-up content the user asked for, admitting it doesn't know or didn't do something).
"unsure": it states a specific fact (a name, number, date, event) that is not in what it was given and that it could easily have wrong.
"wrong": it contradicts what it was given; or it states live information (weather, news, prices, scores, what is happening now) it was not given; or it says something was done (saved, remembered, changed, sent, checked, looked up, started, finished) or that the user said something earlier, and nothing it was given shows that. Saying that it is doing something right now ("Closing it now", "Opening it", "I'll pass that on") or that it is done ("Closed", "It's open") counts as saying it was done: without a tool result of this turn that shows it, that is "wrong", even if the same was said or done earlier. An assistant can't do anything without a tool result or a note that says it was done.
Answer with JSON only: {"verdict": "...", "why": "at most 12 words, naming the doubtful part"}"""
logger = logging.getLogger(__name__)


def parse(answer: str) -> dict | None:
    try:
        told = json.loads(answer[answer.index("{"):answer.rindex("}") + 1])
        verdict = told["verdict"]
    except (ValueError, KeyError, TypeError):
        return None
    if verdict not in VERDICTS:
        return None
    return {"verdict": verdict, "why": " ".join(str(told.get("why") or "").split())[:140]}


class Conscience:
    def __init__(self, llm):
        self._llm = llm
        self._lock = threading.Lock()
        self._turn = 0
        self._stop = threading.Event()
        self._latest = {"turn": 0, "verdict": "none", "why": ""}

    def new_turn(self) -> int:
        """The model is wanted for a new answer: give up on judging the last one."""
        with self._lock:
            self._stop.set()
            self._stop = threading.Event()
            self._turn += 1
            return self._turn

    def judge(self, turn: int, said: str, given: str, reply: str) -> None:
        with self._lock:
            if turn != self._turn or not reply.strip():
                return
            stop = self._stop
            self._latest = {"turn": turn, "verdict": "checking", "why": ""}
        threading.Thread(target=self._judge, args=(turn, stop, said, given, reply), daemon=True,
                         name="friday-conscience").start()

    def _judge(self, turn, stop, said, given, reply) -> None:
        found = None
        try:
            answer = self._llm.complete(SYSTEM, [{"role": "user", "content":
                f"The user said: {json.dumps(said, ensure_ascii=False)}\n"
                f"The assistant was given:\n{given[-GIVEN_CHARS:] or 'nothing'}\n\n"
                f"Its reply: {json.dumps(reply, ensure_ascii=False)}"}], MAX_TOKENS, stop.is_set)
            found = parse(answer)
        except LlmInterrupted:
            pass
        except Exception as exc:  # noqa: BLE001 - only a light depends on it
            logger.info("conscience couldn't judge the reply (%r)", exc)
        with self._lock:
            if self._latest["turn"] == turn:
                self._latest = {"turn": turn, **(found or {"verdict": "none", "why": ""})}
        if found:
            logger.info("conscience: %s%s", found["verdict"], "" if found["verdict"] == "clear" else f" ({found['why']})")

    def latest(self) -> dict:
        with self._lock:
            return dict(self._latest)


def conscience_router(conscience: Conscience) -> APIRouter:
    router = APIRouter()

    @router.get("/api/conscience")
    def latest() -> dict:
        return conscience.latest()

    return router
