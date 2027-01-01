"""Muting by asking. The switches are the tray app's; this only tells it."""
from app.tools import Tool, ToolContext, ToolFailed

_NAMES = {"voice": "Your voice", "mic": "The microphone", "both": "Your voice and the microphone"}


def mute_tool() -> Tool:
    def handler(args: dict, ctx: ToolContext) -> str:
        what, muted = args["what"], args["muted"]
        if not ctx.may_write():
            raise ToolFailed("Stopped.")
        ctx.mute(what, muted)
        for one in ("voice", "mic") if what == "both" else (what,):
            ctx.back(f"mute:{one}:{'off' if muted else 'on'}")
        name, are = _NAMES[what], "are" if what == "both" else "is"
        if not muted:
            return f"{name} {are} on again. Say so in a few words."
        said = f"{name} will be muted as soon as you finish this reply. Say so in one short sentence."
        if what != "voice":
            said += (" Also tell the user that you won't hear them ask for it back: the microphone comes back "
                     "from the tray menu, from Settings, or by typing to you.")
        return said

    return Tool(
        name="set_mute",
        description="Mute or unmute your own voice, the microphone you hear the user with, or both. "
                    "Only for these two: never for a TV, a phone, music or another person.",
        parameters={
            "type": "object",
            "properties": {
                "what": {"type": "string", "enum": ["voice", "mic", "both"]},
                "muted": {"type": "boolean", "description": "true to mute, false to unmute"},
            },
            "required": ["what", "muted"],
        },
        handler=handler,
        changes_state=True,
        typed_ok=True,
        thinks=True,
        backs_figures=False,
        note="used the mute switches",
    )
