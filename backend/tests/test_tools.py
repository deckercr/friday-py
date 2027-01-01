import logging
import threading
import time
from datetime import datetime
from zoneinfo import ZoneInfo

from app.llm import ToolCall
from app.tools import HandOver, Tool, ToolBox, ToolContext, ToolFailed
from app.tools.clock import current_time_tool, now_line

CTX = ToolContext()


def _echo(args, ctx):
    return "echo " + str(args.get("text", ""))


def _box(**extra):
    echo = Tool(
        name="echo",
        description="Echo text.",
        parameters={
            "type": "object",
            "properties": {
                "text": {"type": "string"},
                "n": {"type": "integer"},
                "mode": {"type": "string", "enum": ["a", "b"]},
                "flag": {"type": "boolean"},
                "x": {"type": "number"},
            },
            "required": ["text"],
        },
        handler=_echo,
        note="echoed",
    )
    writer = Tool("writer", "Changes things.", {"type": "object", "properties": {}}, lambda a, c: "done", changes_state=True)
    return ToolBox([echo, writer])


def _call(name, args):
    return ToolCall(id="1", name=name, arguments=args)


def test_schemas_shape_and_typed_filter():
    box = _box()
    names = [s["function"]["name"] for s in box.schemas(typed=False)]
    assert names == ["echo", "writer"]
    s = box.schemas(typed=False)[0]
    assert s["type"] == "function"
    assert set(s["function"]) == {"name", "description", "parameters"}
    assert [s["function"]["name"] for s in box.schemas(typed=True)] == ["echo"]


def test_get_and_note():
    box = _box()
    assert box.get("echo").name == "echo"
    assert box.get("nope") is None
    assert box.note("echo") == "echoed"
    assert box.note("nope") == ""


def test_run_ok():
    assert _box().run(_call("echo", '{"text": "hi"}'), CTX) == "echo hi"


def test_unknown_tool():
    assert _box().run(_call("nope", "{}"), CTX) == "Unknown tool: nope."
    assert _box().run(_call("", ""), CTX) == "Unknown tool: ."


def test_not_json_object():
    for raw in ["not json", "[1]", "3"]:
        assert _box().run(_call("echo", raw), CTX) == "The arguments for echo were not valid JSON."


def test_validation():
    box = _box()
    assert box.run(_call("echo", "{}"), CTX) == "Invalid arguments for echo: text is required."
    assert box.run(_call("echo", '{"text": 3}'), CTX) == "Invalid arguments for echo: text must be a string."
    assert box.run(_call("echo", '{"text": "a", "mode": "c"}'), CTX) == "Invalid arguments for echo: mode must be one of a, b."
    assert box.run(_call("echo", '{"text": "a", "zzz": 1}'), CTX) == "Invalid arguments for echo: zzz is not allowed."
    assert box.run(_call("echo", '{"text": "a", "n": 1.5}'), CTX) == "Invalid arguments for echo: n must be an integer."
    assert box.run(_call("echo", '{"text": "a", "n": true}'), CTX) == "Invalid arguments for echo: n must be an integer."
    assert box.run(_call("echo", '{"text": "a", "flag": 1}'), CTX) == "Invalid arguments for echo: flag must be a boolean."
    assert box.run(_call("echo", '{"text": "a", "x": 1.5, "n": 2, "flag": true}'), CTX) == "echo a"


def test_typed_refuses_state_change(caplog):
    caplog.set_level(logging.INFO)
    out = _box().run(_call("writer", "{}"), ToolContext(typed=True))
    assert out == "That can't be done from a typed message."
    assert "refused" in caplog.text
    assert _box().run(_call("writer", "{}"), CTX) == "done"


def test_handler_exception():
    def boom(a, c):
        raise RuntimeError("secret")

    box = ToolBox([Tool("boom", "d", {"type": "object", "properties": {}}, boom)])
    assert box.run(_call("boom", "{}"), CTX) == "boom failed."


def test_timeout():
    box = ToolBox([Tool("slow", "d", {"type": "object", "properties": {}}, lambda a, c: time.sleep(0.5) or "late", timeout_s=0.05)])
    start = time.monotonic()
    assert box.run(_call("slow", "{}"), CTX) == "slow took too long."
    assert time.monotonic() - start < 0.4


def test_log_line(caplog):
    caplog.set_level(logging.INFO)
    box = _box()
    box.run(_call("echo", '{"text": "hi"}'), CTX)
    assert any(r.getMessage().startswith("tool echo took ") and r.getMessage().endswith(" ms: ok") for r in caplog.records)
    assert "hi" not in caplog.text


def test_now_line():
    now = datetime(2026, 12, 22, 10, 41, tzinfo=ZoneInfo("America/Chicago"))
    assert now_line(now) == "Now: Tuesday, December 22, 2026, 10:41 AM CST."


def test_current_time_tool():
    now = datetime(2026, 12, 22, 10, 41, tzinfo=ZoneInfo("America/Chicago"))
    tool = current_time_tool(lambda: now)
    assert tool.name == "current_time"
    assert tool.note == "checked the time"
    out = tool.handler({}, CTX)
    assert out == "Now: Tuesday, December 22, 2026, 10:41 AM CST. Time zone: CST."
    assert tool.parameters["properties"] == {}


def test_current_time_tool_reads_the_clock_each_call():
    moments = [datetime(2026, 12, 22, 10, 41, tzinfo=ZoneInfo("America/Chicago")),
               datetime(2026, 12, 22, 23, 5, tzinfo=ZoneInfo("America/Chicago"))]
    box = ToolBox([current_time_tool(lambda: moments.pop(0))])
    assert box.run(_call("current_time", "{}"), CTX) == (
        "Now: Tuesday, December 22, 2026, 10:41 AM CST. Time zone: CST.")
    assert box.run(_call("current_time", "{}"), CTX) == (
        "Now: Tuesday, December 22, 2026, 11:05 PM CST. Time zone: CST.")


def test_run_with_status_reports_how_it_went():
    box = _box()
    assert box.run_with_status(_call("echo", '{"text": "hi"}'), CTX) == ("echo hi", "ok")
    assert box.run_with_status(_call("echo", "{}"), CTX)[1] == "error"
    assert box.run_with_status(_call("nope", "{}"), CTX)[1] == "error"
    assert box.run_with_status(_call("writer", "{}"), ToolContext(typed=True))[1] == "refused"
    slow = ToolBox([Tool("slow", "d", {"type": "object", "properties": {}},
                         lambda a, c: time.sleep(0.5) or "late", timeout_s=0.05)])
    assert slow.run_with_status(_call("slow", "{}"), CTX) == ("slow took too long.", "timeout")


def test_tool_failed_reports_its_text_as_an_error(caplog):
    caplog.set_level(logging.INFO)

    def fail(a, c):
        raise ToolFailed("The service is down.")

    box = ToolBox([Tool("svc", "d", {"type": "object", "properties": {}}, fail, note="did it")])
    assert box.run_with_status(_call("svc", "{}"), CTX) == ("The service is down.", "error")
    assert any(r.getMessage().startswith("tool svc took ") and r.getMessage().endswith(" ms: error")
               for r in caplog.records)


def test_should_stop_ends_the_wait_for_a_running_tool(caplog):
    caplog.set_level(logging.INFO)
    box = ToolBox([Tool("slow", "d", {"type": "object", "properties": {}},
                        lambda a, c: time.sleep(2) or "late", timeout_s=5.0)])
    started = time.monotonic()
    assert box.run_with_status(_call("slow", "{}"), CTX, should_stop=lambda: time.monotonic() - started > 0.1) \
        == ("Stopped.", "cancelled")
    assert time.monotonic() - started < 0.5
    assert any(r.getMessage().endswith(" ms: cancelled") for r in caplog.records)


def test_logged_tool_name_is_sanitized(caplog):
    caplog.set_level(logging.INFO)
    box = _box()
    box.run(_call("bad\nname {x}" + "z" * 100, "{}"), CTX)
    line = next(r.getMessage() for r in caplog.records if r.getMessage().startswith("tool "))
    name = line.split(" ")[1]
    assert name.startswith("bad?name??x?zzz") and len(name) == 64
    assert "\n" not in line


_EMPTY = {"type": "object", "properties": {}}


def test_commit_point_refuses_after_timeout():
    wrote = []

    def handler(args, ctx):
        time.sleep(0.3)
        wrote.append(ctx.may_write())
        return "done"

    box = ToolBox([Tool("w", "", _EMPTY, handler, timeout_s=0.1, changes_state=True)])
    assert box.run_with_status(_call("w", "{}"), ToolContext()) == ("w took too long.", "timeout")
    time.sleep(0.4)
    assert wrote == [False]


def test_commit_point_once_approved_ignores_timeout_and_stop():
    stop = threading.Event()

    def handler(args, ctx):
        assert ctx.may_write()
        stop.set()
        time.sleep(0.3)
        return "saved"

    box = ToolBox([Tool("w", "", _EMPTY, handler, timeout_s=0.1, changes_state=True)])
    assert box.run_with_status(_call("w", "{}"), ToolContext(), should_stop=stop.is_set) == ("saved", "ok")


def test_commit_point_refuses_after_stop():
    wrote = []
    stop = threading.Event()
    stop.set()

    def handler(args, ctx):
        time.sleep(0.3)
        wrote.append(ctx.may_write())
        return "done"

    box = ToolBox([Tool("w", "", _EMPTY, handler, timeout_s=5, changes_state=True)])
    assert box.run_with_status(_call("w", "{}"), ToolContext(), should_stop=stop.is_set) == ("Stopped.", "cancelled")
    time.sleep(0.4)
    assert wrote == [False]


def test_read_only_tool_may_write_is_harmless():
    seen = []

    def handler(args, ctx):
        seen.append(ctx.may_write())
        time.sleep(0.3)
        return "late"

    box = ToolBox([Tool("r", "", _EMPTY, handler, timeout_s=0.1)])
    assert box.run_with_status(_call("r", "{}"), ToolContext()) == ("r took too long.", "timeout")
    assert seen == [True]


def test_handover_status():
    def handler(args, ctx):
        raise HandOver("Okay. Please repeat three sentences after me.")

    box = ToolBox([Tool("h", "", _EMPTY, handler, changes_state=True)])
    assert box.run_with_status(_call("h", "{}"), ToolContext()) == (
        "Okay. Please repeat three sentences after me.", "handover")


def _names(schemas):
    return {s["function"]["name"] for s in schemas}


def _picture_box(ran):
    def tool(name, **how):
        return Tool(name, name, {"type": "object", "properties": {}}, lambda args, ctx: ran.append(name) or "ok", **how)

    return ToolBox([tool("look"), tool("change", changes_state=True),
                    tool("change_typed", changes_state=True, typed_ok=True), tool("suggest", proposes=True)])


def test_a_looking_turn_is_offered_nothing_that_changes():
    box = _picture_box([])
    assert _names(box.schemas(typed=True, looking=True)) == {"look"}
    assert _names(box.schemas(typed=False, looking=True)) == {"look"}
    assert _names(box.lookups(looking=True)) == {"look"}
    assert _names(box.schemas(typed=False)) == {"look", "change", "change_typed", "suggest"}


def test_a_looking_turn_cannot_run_what_it_was_not_offered():
    ran = []
    box = _picture_box(ran)
    for name in ("change", "change_typed", "suggest"):
        for typed in (True, False):
            _, status = box.run_with_status(_call(name, "{}"), ToolContext(typed=typed, looking=True))
            assert status == "refused"
    assert ran == []
    assert box.run_with_status(_call("look", "{}"), ToolContext(looking=True)) == ("ok", "ok")


def test_proposing_a_match_level_counts_as_a_first_step_to_a_change():
    from app.tools.levels import level_tools
    assert [t.name for t in level_tools(None) if t.proposes] == ["propose_match_level"]
