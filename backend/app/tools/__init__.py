"""Tools Friday's model can call; the backend runs them and returns short strings."""

import json
import logging
import threading
import time
from dataclasses import dataclass
from typing import Callable

from app.llm import ToolCall

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ToolContext:
    typed: bool = False
    draft: bool = False


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    parameters: dict
    handler: Callable[[dict, ToolContext], str]
    timeout_s: float = 5.0
    changes_state: bool = False
    note: str = ""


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
    def __init__(self, tools: list[Tool]):
        self._tools = {t.name: t for t in tools}

    def schemas(self, typed: bool) -> list[dict]:
        return [
            {
                "type": "function",
                "function": {"name": t.name, "description": t.description, "parameters": t.parameters},
            }
            for t in self._tools.values()
            if not (typed and t.changes_state)
        ]

    def get(self, name: str) -> Tool | None:
        return self._tools.get(name)

    def note(self, name: str) -> str:
        tool = self._tools.get(name)
        return tool.note if tool else ""

    def run(self, call: ToolCall, ctx: ToolContext) -> str:
        return self.run_with_status(call, ctx)[0]

    def run_with_status(self, call: ToolCall, ctx: ToolContext) -> tuple[str, str]:
        """The result string and how it went: ok, error, timeout or refused."""
        started = time.monotonic()
        result, status = self._run(call, ctx)
        ms = int((time.monotonic() - started) * 1000)
        logger.info("tool %s took %d ms: %s", call.name, ms, status)
        return result, status

    def _run(self, call: ToolCall, ctx: ToolContext) -> tuple[str, str]:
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
        if tool.changes_state and ctx.typed:
            return "That can't be done from a typed message.", "refused"

        box: dict = {}

        def work():
            try:
                box["result"] = str(tool.handler(args, ctx))
            except Exception:
                logger.exception("tool %s raised", name)
                box["error"] = True

        thread = threading.Thread(target=work, daemon=True, name=f"tool-{name}")
        thread.start()
        thread.join(tool.timeout_s)
        if thread.is_alive():
            return f"{name} took too long.", "timeout"
        if "error" in box:
            return f"{name} failed.", "error"
        return box["result"], "ok"
