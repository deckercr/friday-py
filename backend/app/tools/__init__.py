"""Tools Friday's model can call; the backend runs them and returns short strings."""

import json
import logging
import re
import threading
import time
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Callable

from app.llm import ToolCall

if TYPE_CHECKING:
    from app.files import Document
    from app.identity import TurnIdentity
    from app.voiceid import VoiceMatch

logger = logging.getLogger(__name__)


class ToolFailed(Exception):
    """A handler raises this to report a failure; the text is what she is told."""


class HandOver(Exception):
    """A handler raises this to end her reply; `spoken` is said instead."""

    def __init__(self, spoken: str):
        super().__init__(spoken)
        self.spoken = spoken


@dataclass(frozen=True)
class ToolContext:
    typed: bool = False
    draft: bool = False
    # She has the user's files before her: nothing that changes something may run.
    looking: bool = False
    # The documents among them, in the order she knows them by.
    files: "tuple[Document, ...]" = ()
    # Puts pages that are pictures before her, each with its label.
    show: "Callable[[list[tuple[str, bytes]]], None]" = lambda pages: None
    # Blocking (<= 1 s) look at this turn's voice match; None = not confirmed.
    speaker: Callable[[], "VoiceMatch | None"] | None = None
    session: object | None = None  # the VoiceSession
    # This turn's TurnIdentity (who is speaking, at which tier); None = unknown.
    identity: Callable[[], "TurnIdentity | None"] | None = None
    # A state-changing handler calls this right before its write; False means
    # the call was already given up on and it must write nothing.
    may_write: Callable[[], bool] = lambda: True
    # Tells the window something ("open", "close" or "refresh" the Qwen Code pane).
    window: Callable[[str], None] = lambda what: None
    # Tells the client to mute (True) or unmute "voice", "mic" or "both".
    mute: Callable[[str, bool], None] = lambda what, muted: None
    # The user's words this turn; None = not known.
    asked: str | None = None
    # Those words alone, when `asked` also holds her question that a "yes" answers.
    said: str | None = None
    # Those words are a plain yes to a removal she proposed (server.py decides).
    agrees: bool = False
    # What she said last, which a short answer is to; None = not known.
    hers: str | None = None
    # A fact this turn may now state (see truth.py).
    back: Callable[[str], None] = lambda fact: None


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    parameters: dict
    handler: Callable[[dict, ToolContext], str]
    timeout_s: float = 5.0
    changes_state: bool = False
    proposes: bool = False  # changes nothing yet, but the user's next "yes" would
    note: str = ""
    typed_ok: bool = False  # a typed message may use it although it changes something
    thinks: bool = False  # never called without reasoning first
    backs_figures: bool = True  # figures in its result may be stated as live ones


_TYPES = {
    "string": (str, "a string"),
    "number": ((int, float), "a number"),
    "integer": (int, "an integer"),
    "boolean": (bool, "a boolean"),
}


def _validate(schema: dict, args: dict) -> str | None:
    props = schema.get("properties", {})
    for key in schema.get("required", []):
        if key not in args:
            return f"{key} is required"
    for key, value in args.items():
        spec = props.get(key)
        if spec is None:
            return f"{key} is not allowed"
        kind = spec.get("type")
        if kind in _TYPES:
            py, words = _TYPES[kind]
            is_bool = isinstance(value, bool)
            if not isinstance(value, py) or (is_bool and kind != "boolean"):
                return f"{key} must be {words}"
        if "enum" in spec and value not in spec["enum"]:
            return f"{key} must be one of {', '.join(str(v) for v in spec['enum'])}"
    return None


class ToolBox:
    def __init__(self, tools: list[Tool], work=None):
        self.work = work  # QwenWork, for what she is told of it each turn
        self._tools = {t.name: t for t in tools}

    def without(self, name: str) -> "ToolBox":
        if name not in self._tools:
            return self
        return ToolBox([t for t in self._tools.values() if t.name != name], work=self.work)

    def schemas(self, typed: bool, looking: bool = False) -> list[dict]:
        return self._schemas(lambda t: (not typed or t.typed_ok or not t.changes_state)
                             and not (looking and self._leads_to_change(t)))

    def lookups(self, looking: bool = False) -> list[dict]:
        """The tools that only look up live figures."""
        return self._schemas(lambda t: t.backs_figures and not t.changes_state
                             and not (looking and self._leads_to_change(t)))

    @staticmethod
    def _leads_to_change(tool: Tool) -> bool:
        return tool.changes_state or tool.proposes

    def _schemas(self, wanted: Callable[[Tool], bool]) -> list[dict]:
        return [
            {
                "type": "function",
                "function": {"name": t.name, "description": t.description, "parameters": t.parameters},
            }
            for t in self._tools.values()
            if wanted(t)
        ]

    def get(self, name: str) -> Tool | None:
        return self._tools.get(name)

    def note(self, name: str) -> str:
        tool = self._tools.get(name)
        return tool.note if tool else ""

    def run(self, call: ToolCall, ctx: ToolContext) -> str:
        return self.run_with_status(call, ctx)[0]

    def run_with_status(self, call: ToolCall, ctx: ToolContext,
                        should_stop: Callable[[], bool] = lambda: False) -> tuple[str, str]:
        """The result string and how it went: ok, error, timeout, refused or
        cancelled (should_stop turned true while the handler ran) or
        handover (the handler ended her reply; the result is what to say)."""
        started = time.monotonic()
        result, status = self._run(call, ctx, should_stop)
        ms = int((time.monotonic() - started) * 1000)
        logger.info("tool %s took %d ms: %s", re.sub(r"[^A-Za-z0-9_.-]", "?", call.name)[:64], ms, status)
        return result, status

    def _run(self, call: ToolCall, ctx: ToolContext, should_stop: Callable[[], bool]) -> tuple[str, str]:
        name = call.name
        tool = self._tools.get(name)
        if tool is None:
            return f"Unknown tool: {name}.", "error"
        try:
            args = json.loads(call.arguments) if call.arguments.strip() else {}
        except (ValueError, TypeError):
            args = None
        if not isinstance(args, dict):
            return f"The arguments for {name} were not valid JSON.", "error"
        reason = _validate(tool.parameters, args)
        if reason:
            return f"Invalid arguments for {name}: {reason}.", "error"
        if ctx.looking and self._leads_to_change(tool):
            return "Nothing can be changed or started while you look at a file.", "refused"
        if tool.changes_state and ctx.typed and not tool.typed_ok:
            return "That can't be done from a typed message.", "refused"

        box: dict = {}
        lock = threading.Lock()
        state = {"committed": False, "abandoned": False}
        run_ctx = ctx

        if tool.changes_state:
            def may_write() -> bool:
                with lock:
                    if state["abandoned"]:
                        return False
                    state["committed"] = True
                    return True

            run_ctx = replace(ctx, may_write=may_write)

        def work():
            try:
                box["result"] = str(tool.handler(args, run_ctx))
            except HandOver as exc:
                box["handover"] = exc.spoken
            except ToolFailed as exc:
                box["failed"] = str(exc)
            except Exception:
                logger.exception("tool %s raised", name)
                box["error"] = True

        thread = threading.Thread(target=work, daemon=True, name=f"tool-{name}")
        thread.start()
        deadline = time.monotonic() + tool.timeout_s
        while thread.is_alive():
            with lock:
                committed = state["committed"]
                remaining = deadline - time.monotonic()
                if not committed:
                    if remaining <= 0:
                        state["abandoned"] = True
                        return f"{name} took too long.", "timeout"
                    if should_stop():
                        state["abandoned"] = True
                        return "Stopped.", "cancelled"
            if committed:
                # Writing: its real result matters more than the clock.
                thread.join()
                break
            thread.join(min(0.05, remaining))
        if "handover" in box:
            return box["handover"], "handover"
        if "failed" in box:
            return box["failed"], "error"
        if "error" in box:
            return f"{name} failed.", "error"
        return box["result"], "ok"
