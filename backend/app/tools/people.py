"""Tools about people: who is talking, privacy from the admin, guests, removal.
Code checks who is speaking, so she can't be talked past the rules."""
import logging
import re
import time
from datetime import datetime, timezone
from typing import Callable

from app.identity import GUEST, STRONG, identity_line, sees_household
from app.memory.archive import PRIMARY_PERSON_ID
from app.memory.visibility import Visibility
from app.tools import Tool, ToolContext, ToolFailed

EXPIRES_SECONDS = 120
MAX_FACTS = 20
MAX_NAME = 40
NOT_CONFIRMED_TEXT = "I couldn't confirm your voice this time; please say it again."
TOO_SHORT_TEXT = "That was too short to be sure of your voice; please ask again in a longer sentence."
STOPPED_TEXT = "Stopped."
PRIVATE_TEXT = "Their memories are private."
logger = logging.getLogger(__name__)


def strong_speaker(ctx: ToolContext, allow_guest: bool = False, people=None,
                   own: str | None = None) -> int:
    """The turn's speaker when sure of the voice (strong; a guest where allowed).
    A turn too short to score uses the session's last scored voice from the last
    2 minutes if that was a sure match, unless `own` is given: then the turn's own
    voice must be sure, and `own` is what a too-short turn is told. That is for what
    is private or can't be undone, as anyone can say a quick "yes"."""
    identity = ctx.identity() if ctx.identity else None
    if identity is None or identity.speaker_id is None:
        raise ToolFailed(NOT_CONFIRMED_TEXT)
    if identity.source == "short":
        if own is not None:
            raise ToolFailed(own)
        earlier = getattr(ctx.session, "previous_voice", None)
        match = earlier(EXPIRES_SECONDS) if earlier is not None else None
        if match is None or not match.known or match.best_person_id is None:
            raise ToolFailed(NOT_CONFIRMED_TEXT)
        pid = match.best_person_id
        if pid != identity.speaker_id:
            raise ToolFailed(NOT_CONFIRMED_TEXT)  # someone else has spoken since
        info = people.get(pid) if people is not None else None
        if info is None or info.relationship == "unknown" or (not info.family and not allow_guest):
            raise ToolFailed(NOT_CONFIRMED_TEXT)
        return pid
    if identity.tier == STRONG or (allow_guest and identity.tier == GUEST):
        return identity.speaker_id
    raise ToolFailed(NOT_CONFIRMED_TEXT)


def look_up_person_tool(recall) -> Tool:
    def look_up(args: dict, ctx: ToolContext) -> str:
        identity = ctx.identity() if ctx.identity else None
        if identity is None or not sees_household(identity):
            return ("Family facts can't be shared this turn: the voice isn't confirmed as family. Say you aren't sure who's "
                    "asking, and that a longer sentence would tell you. Name nobody.")
        # Shared facts only: private ones reach her with the turn, which is then marked private.
        found = recall.recall(Visibility((), True, False), args["who"], None)
        lines = dict.fromkeys(f.text for f in [*found.core, *found.facts])
        if not lines:
            return "No family facts are saved. Say you don't know, and ask."
        return "Saved family facts:\n" + "\n".join(f"- {t}" for t in lines) + \
            "\nIf none of these, nor what you remember, answers it, say you don't know. Never guess."

    return Tool("look_up_person", "Look up what is saved about someone in the family or a friend, such as their name.",
                {"type": "object", "properties": {"who": {"type": "string", "description": "e.g. 'the speaker\'s son'"}},
                 "required": ["who"]}, look_up, thinks=True)


def people_tools(store, people, clock: Callable[[], float] = time.monotonic) -> list[Tool]:
    def find(name: str, ctx: ToolContext, speaker: int | None = None) -> int:
        """A person by name (case-insensitive), never the shared unknown person.
        "me" is the speaker; "the guest" is the most recent guest of this session."""
        wanted = name.strip().lower()
        if not wanted:
            raise ToolFailed("Which person?")
        if wanted in ("me", "myself", "i") and speaker is not None:
            return speaker
        if wanted in ("guest", "the guest", "the new guest"):
            last = getattr(ctx.session, "last_guest_id", None)
            if last is not None and people.get(last) is not None:
                return last
        for person in store.list_people():
            if person.name and person.name.lower() == wanted:
                return person.id
        raise ToolFailed(f"I don't know anyone called {name.strip()}.")

    def label(pid: int) -> str:
        info = people.get(pid)
        return (info.name if info and info.name else "that guest")

    def who(args: dict, ctx: ToolContext) -> str:
        identity = ctx.identity() if ctx.identity else None
        if identity is None:
            return "Speaker this turn: unknown: no private memories this turn, and memories can't be changed."
        match = ctx.speaker() if ctx.speaker else None
        score = (f" Match score {match.best_score:.2f}."
                 if match is not None and match.best_score is not None else " No match score this turn.")
        return identity_line(identity) + score

    def set_admin_can_see(args: dict, ctx: ToolContext) -> str:
        speaker = strong_speaker(ctx, allow_guest=True, people=people, own=TOO_SHORT_TEXT)
        target = find(args["person"], ctx, speaker)
        on = args["on"]
        if target == PRIMARY_PERSON_ID:
            raise ToolFailed("The admin can always see their own memories.")
        if target != speaker:
            if speaker != PRIMARY_PERSON_ID:
                raise ToolFailed("Only that person can change their own setting.")
            if on:
                raise ToolFailed(f"Only {label(target)} can turn that back on.")
        if not ctx.may_write():
            raise ToolFailed(STOPPED_TEXT)
        store.set_admin_can_see(target, on)
        people.invalidate()
        who_ = "your" if target == speaker else f"{label(target)}'s"
        return (f"Done: the admin {'can' if on else 'can no longer'} see {who_} private memories.")

    def recall_person(args: dict, ctx: ToolContext) -> str:
        identity = ctx.identity() if ctx.identity else None
        if ctx.typed or (identity is not None and identity.source == "typed"):
            raise ToolFailed("Asking about someone else's memories only works by voice.")
        speaker = strong_speaker(ctx, people=people, own=TOO_SHORT_TEXT)
        if speaker != PRIMARY_PERSON_ID:
            raise ToolFailed("Only the admin can ask that.")
        target = find(args["person"], ctx, speaker)
        if target == PRIMARY_PERSON_ID:
            raise ToolFailed("Those are your own memories; just ask.")
        info = people.get(target)
        if info is None or not info.admin_can_see:
            raise ToolFailed(PRIVATE_TEXT)
        facts = store.person_facts(target, 200)
        topic = [w for w in args.get("topic", "").lower().split() if len(w) > 2]
        if topic:
            facts = [f for f in facts if any(w in f.lower() for w in topic)]
        facts = facts[:MAX_FACTS]
        if ctx.session is not None:
            ctx.session.private_used = True
            ctx.session.no_extract = True
        logger.info("recall_person_memories: person %s, %d facts", target, len(facts))
        if not facts:
            return f"No private memories found for {label(target)}."
        return f"{label(target)}'s private memories:\n" + "\n".join(f"- {f}" for f in facts)

    def name_guest(args: dict, ctx: ToolContext) -> str:
        speaker = strong_speaker(ctx, allow_guest=True, people=people)
        name = args["name"].strip()
        if not name or len(name) > MAX_NAME:
            raise ToolFailed("That isn't a name I can use.")
        info = people.get(speaker)
        if info is not None and info.relationship == "guest":
            target = speaker
        elif speaker == PRIMARY_PERSON_ID:
            target = getattr(ctx.session, "last_guest_id", None)
            if target is None or people.get(target) is None:
                raise ToolFailed("I haven't heard a guest this session.")
        else:
            raise ToolFailed("Only a guest or the admin can name a guest.")
        if not ctx.may_write():
            raise ToolFailed(STOPPED_TEXT)
        try:
            store.name_person(target, name)
        except ValueError:
            raise ToolFailed(f"The name {name} is already taken.")
        people.invalidate()
        return f"Done: the guest is now called {name}."

    def set_my_name(args: dict, ctx: ToolContext) -> str:
        speaker = strong_speaker(ctx, allow_guest=True, people=people)
        name = args["name"].strip()
        if not name or len(name) > MAX_NAME:
            raise ToolFailed("That isn't a name I can use.")
        if not ctx.may_write():
            raise ToolFailed(STOPPED_TEXT)
        try:
            store.name_person(speaker, name)
        except ValueError:
            raise ToolFailed("Someone else already has that name.")
        people.invalidate()
        return f"Your name is now {name}."

    def merge_guest(args: dict, ctx: ToolContext) -> str:
        if strong_speaker(ctx, people=people, own=TOO_SHORT_TEXT) != PRIMARY_PERSON_ID:
            raise ToolFailed("Only the admin can merge people.")
        source = find(args["guest"], ctx)
        target = find(args["into"], ctx)
        source_info = people.get(source)
        if source_info is None or source_info.relationship != "guest":
            raise ToolFailed("Only a guest can be merged into someone.")
        into = people.get(target)
        if not source_info.admin_can_see and (into is None or into.admin_can_see):
            raise ToolFailed(PRIVATE_TEXT)
        if not ctx.may_write():
            raise ToolFailed(STOPPED_TEXT)
        name = label(source)
        try:
            store.merge_person(source, target)
        except ValueError as exc:
            raise ToolFailed(str(exc))
        if getattr(ctx.session, "last_guest_id", None) == source:
            ctx.session.last_guest_id = target
        people.invalidate()
        return f"Done: {name} is now merged into {label(target)}."

    def removal_yes(pid: int) -> str:
        return f'"Yes, remove {label(pid)} and all their memories."'

    def remove(args: dict, ctx: ToolContext) -> str:
        if strong_speaker(ctx, people=people, own=TOO_SHORT_TEXT) != PRIMARY_PERSON_ID:
            raise ToolFailed("Only the admin can remove people.")
        target = find(args["person"], ctx)
        if target == PRIMARY_PERSON_ID:
            raise ToolFailed("The admin can't be removed.")
        session = ctx.session
        if session is None:
            raise ToolFailed(NOT_CONFIRMED_TEXT)
        # A draft that hasn't committed yet will own the next turn number.
        pending_turn = ctx.draft and not getattr(session, "committed_this_turn", True)
        stamp = session.turn_no + (1 if pending_turn else 0)
        session.pending_removal = (target, stamp, clock())
        return (f"Proposed: remove {label(target)} with all their messages and memories. "
                "Ask the admin to confirm on their next turn; it expires in 2 minutes. A bare yes "
                f"is too short to know their voice by, so ask them to say: {removal_yes(target)}")

    def confirm_remove(args: dict, ctx: ToolContext) -> str:
        session = ctx.session
        if session is None:
            raise ToolFailed(NOT_CONFIRMED_TEXT)
        pending = getattr(session, "pending_removal", None)
        if pending is None:
            raise ToolFailed("Nothing is waiting to confirm: no removal has been proposed yet. "
                             "Call remove_person first, then ask them to confirm.")
        target, turn_no, at = pending
        if session.turn_no <= turn_no:
            raise ToolFailed("Please confirm on your next turn.")
        if clock() - at > EXPIRES_SECONDS:
            session.pending_removal = None
            raise ToolFailed("That removal has expired.")
        if strong_speaker(ctx, people=people, own=(
                "That was too short to be sure of your voice, and a removal can't be undone. "
                f"Please say: {removal_yes(target)}")) != PRIMARY_PERSON_ID:
            raise ToolFailed("Only the admin can confirm that.")
        if not ctx.agrees:
            raise ToolFailed("They didn't say yes to it, so nobody was removed. If they do want it, ask them to say: "
                             f"{removal_yes(target)}")
        name = label(target)
        # Whole names: "Ann Marie" is not Ann, and in "Ann Marie Smith" a Marie
        # Smith may be meant. Only a name inside the waiting person's own is fine.
        def spans(who: str) -> list[tuple[int, int]]:
            return [m.span() for m in re.finditer(rf"\b{re.escape(who)}\b", ctx.said or "", re.IGNORECASE)]

        own = spans(name)
        other = next((p.name for p in store.list_people() if p.name and any(
            not any(a <= start and end <= b for a, b in own) for start, end in spans(p.name))), None)
        if other is not None:
            raise ToolFailed(f"They named {other}, but it is {name} who waits to be removed. "
                             "Nobody was removed. Ask who they mean.")
        if not ctx.may_write():
            raise ToolFailed(STOPPED_TEXT)
        try:
            count = store.remove_person(target, datetime.now(timezone.utc))
        except ValueError as exc:
            session.pending_removal = None
            raise ToolFailed(str(exc))
        session.pending_removal = None
        if getattr(session, "last_guest_id", None) == target:
            session.last_guest_id = None
        people.invalidate()
        return f"Done: {name} is removed, with {count} messages and their memories."

    name_param = {"type": "string"}
    return [
        Tool("who_is_talking", "Say who the voice this turn is taken to be, and how sure.",
             {"type": "object", "properties": {}}, who),
        Tool("set_admin_can_see",
             "Let or stop the admin seeing a person's private memories. A person can set their "
             "own (person: \"me\"); the admin can only turn someone's off.",
             {"type": "object", "properties": {"person": name_param, "on": {"type": "boolean"}},
              "required": ["person", "on"]}, set_admin_can_see, changes_state=True),
        Tool("recall_person_memories",
             "Admin only: read another person's private memories (up to 20), optionally about a "
             "topic. Refused if that person has made them private.",
             {"type": "object", "properties": {"person": name_param, "topic": {"type": "string"}},
              "required": ["person"]}, recall_person),
        Tool("name_guest", "Name a guest: the guest speaking, or the admin naming the latest guest.",
             {"type": "object", "properties": {"name": name_param}, "required": ["name"]},
             name_guest, changes_state=True),
        Tool("set_my_name", "Set the speaker's own name (only theirs, never another person's).",
             {"type": "object", "properties": {"name": name_param}, "required": ["name"]},
             set_my_name, changes_state=True),
        Tool("merge_guest", "Admin only: fold a guest into another person (same person, new name).",
             {"type": "object", "properties": {"guest": name_param, "into": name_param},
              "required": ["guest", "into"]}, merge_guest, changes_state=True),
        Tool("remove_person",
             "Admin only: propose removing a person and everything of theirs. Then ask the admin "
             "to confirm; call confirm_remove_person on their next turn after a yes.",
             {"type": "object", "properties": {"person": name_param}, "required": ["person"]},
             remove, changes_state=True),
        Tool("confirm_remove_person", "Carry out the removal the admin just agreed to.",
             {"type": "object", "properties": {}}, confirm_remove, changes_state=True),
    ]
