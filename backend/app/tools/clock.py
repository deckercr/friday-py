from datetime import datetime
from typing import Callable

from app.tools import Tool, ToolContext


def now_line(now: datetime) -> str:
    return now.strftime("Now: %A, %B %-d, %Y, %-I:%M %p %Z.")


def current_time_tool(now: Callable[[], datetime] = lambda: datetime.now().astimezone()) -> Tool:
    def handler(args: dict, ctx: ToolContext) -> str:
        moment = now()
        return f"{now_line(moment)} Time zone: {moment.tzname()}."

    return Tool(
        name="current_time",
        description="Get the current date and time.",
        parameters={"type": "object", "properties": {}},
        handler=handler,
        note="checked the time",
    )
