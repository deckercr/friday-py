"""Voice ID tools: status, enrolment, learning from a conversation, forgetting."""
import time
from datetime import datetime
from typing import Callable

from app.enrolment import EnrolCommand, is_plausible_name
from app.memory.archive import PRIMARY_PERSON_ID
from app.tools import HandOver, Tool, ToolContext, ToolFailed
from app.tools.levels import allowed_range, level_tools
from app.voiceid import PROVISIONAL_MATCH_SCORE, VoiceMatch

NOT_CONFIRMED_TEXT = "I couldn't confirm your voice this time; please say it again."
UNAVAILABLE_TEXT = "Voice ID isn't available right now."
NOTHING_TO_LEARN_TEXT = "There's nothing from this conversation to learn yet."
NO_CANDIDATES_TEXT = "I didn't find any clear, long enough turns of yours in this conversation yet."
STOPPED_TEXT = "Stopped."

_EMPTY = {"type": "object", "properties": {}}


def _when(at) -> str:
    """ " at 11:27 PM today" or " on December 21 at 9:05 AM"; "" without a time."""
    if at is None:
        return ""
    local = at.astimezone()
    clock = local.strftime("%I:%M %p").lstrip("0")
    if local.date() == datetime.now().astimezone().date():
        return f", at {clock} today"
    return f", on {local:%B} {local.day} at {clock}"


_LEVEL_LABEL = {"strong": "strong", "between": "in-between"}


def _change_text(entry) -> str:
    """'household strong 0.50 to 0.51, at 11:27 PM today (undone at 11:28 PM today)'."""
    who = "household " if entry.scope_person_id is None else ""
    moves = ", ".join(f"{who}{_LEVEL_LABEL[level]} {old:.2f} to {new:.2f}"
                      for level, old, new in entry.moves)
    text = moves + _when(entry.at)
    if entry.undone:
        text += f" (undone {_when(entry.undone_at)[2:]})" if entry.undone_at else " (undone)"
    return text


def _pct(score: float) -> str:
    return f"{round(score * 100)}%"


def _known_match(ctx: ToolContext) -> VoiceMatch:
    match = ctx.speaker() if ctx.speaker else None
    if match is None or not match.known or match.best_person_id is None:
        raise ToolFailed(NOT_CONFIRMED_TEXT)
    return match


def voice_tools(prints, levels, people_name: Callable[[int], str | None],
                clock: Callable[[], float] = time.time) -> list[Tool]:
    def level_line(levels_for, name: str | None = None) -> str:
        whose = ((f"{name}'s own" if name else "your own") if levels_for.own
                 else "the household's")
        return f"Levels ({whose}): strong {levels_for.strong:.2f}, in-between {levels_for.between:.2f}."

    def status(args: dict, ctx: ToolContext) -> str:
        match = ctx.speaker() if ctx.speaker else None
        if match is None:
            return ("I couldn't get a voice result for this turn. "
                    f"Using the household's levels: strong {levels.household().strong:.2f}, "
                    f"in-between {levels.household().between:.2f}.")
        note = ""
        if match.reason == "too_short" and not match.someone_elses and ctx.session is not None:
            earlier = getattr(ctx.session, "previous_voice", None)
            before = earlier(120) if earlier is not None else None
            if before is not None and before.known and before.best_person_id is not None:
                match = before
                note = "This turn was too short to score; from your last scored turn: "
        if not match.known or match.best_person_id is None:
            household = levels.household()
            if match.reason == "scored" and match.best_score is not None:
                heard = f"This turn's voice didn't match anyone strongly (best {_pct(match.best_score)})."
            else:
                heard = f"This turn's voice wasn't scored ({match.reason.replace('_', ' ')})."
            return (f"{heard} Using the household's levels: strong {household.strong:.2f}, "
                    f"in-between {household.between:.2f}.")
        pid = match.best_person_id
        # The stored name first (it may have changed since the prints were read);
        # only the matched speaker's own name is ever shown.
        stored = people_name(pid) or match.best_name
        name = stored or "you"
        parts = [f"{note}{name}, {_pct(match.best_score)} match." if note
                 else f"This turn: {name}, {_pct(match.best_score)} match."]
        average = levels.recent_average(pid)
        if average is not None:
            parts.append(f"Recent average {_pct(average)}.")
        counts = prints.sample_counts(pid)
        if counts:
            parts.append("Samples: " + "; ".join(
                f"{mic}: {anchors} readings, {learned} learned"
                for mic, (anchors, learned) in sorted(counts.items())) + ".")
        parts.append(level_line(levels.for_person(pid), stored))
        floor = levels.floor(pid)
        if floor is None:
            parts.append("No other voice measured yet.")
        else:
            parts.append(f"The highest another voice reached against {stored or 'you'} is {floor:.2f}.")
        ranges = []
        for level, label in (("strong", "strong"), ("between", "in-between")):
            lo, hi = allowed_range(levels, pid, level)
            ranges.append(f"{label} {lo:.2f} to {hi:.2f}" if lo != hi else f"{label} stays at {lo:.2f}")
        parts.append("Changes allowed right now: " + "; ".join(ranges) + ".")
        scopes = [pid, None] if pid == PRIMARY_PERSON_ID else [pid]
        recent, earlier = levels.recent_changes(scopes)
        if recent:
            listed = "; ".join(_change_text(e) for e in recent)
            more = f" (and {earlier} earlier)" if earlier else ""
            parts.append(f"Changes in the last 24 hours{more}: {listed}.")
        else:
            parts.append("No level changes in the last 24 hours.")
        last = levels.last_change(pid)
        if last:
            moved = [r for r in last if abs(r.new_value - r.old_value) > 1e-9] or last
            parts.append("The last change can be undone: " + ", ".join(
                f"{_LEVEL_LABEL[r.level]} {r.new_value:.2f} back to {r.old_value:.2f}"
                for r in moved) + (f" (made {_when(last[0].at)[2:]})" if last[0].at else "") + ".")
        else:
            parts.append(f"{stored} has no level changes to undo." if stored
                         else "No level changes of yours to undo.")
        return " ".join(parts)

    def start_enrolment(args: dict, ctx: ToolContext) -> str:
        session = ctx.session
        enrolment = getattr(session, "enrolment", None)
        if enrolment is None:
            raise ToolFailed(UNAVAILABLE_TEXT)
        person = args["person"].strip()
        if not person:
            raise ToolFailed("Who should I enrol?")
        if person.lower() == "me":
            command = EnrolCommand("self", None, "")
        else:
            if not is_plausible_name(person):
                raise ToolFailed("That doesn't sound like a name.")
            relationship = args.get("relationship", "").strip().lower() or "family"
            command = EnrolCommand("introduce", person.title(), relationship)
        match = ctx.speaker() if ctx.speaker else None
        if match is None:
            if prints.has_any_anchors():
                raise ToolFailed(NOT_CONFIRMED_TEXT)
            match = VoiceMatch("no_prints", 0.0, "unknown")
        if not ctx.may_write():
            raise ToolFailed(STOPPED_TEXT)
        raise HandOver(enrolment.begin(command, match))

    def learn(args: dict, ctx: ToolContext) -> str:
        match = _known_match(ctx)
        pid = match.best_person_id
        conversation_id = getattr(ctx.session, "conversation_id", lambda: None)()
        if conversation_id is None:
            raise ToolFailed(NOTHING_TO_LEARN_TEXT)
        floor = match.strong_level if match.strong_level is not None else PROVISIONAL_MATCH_SCORE
        rows = prints.learn_candidates(pid, conversation_id, min_score_for=floor)
        if not rows:
            raise ToolFailed(NO_CANDIDATES_TEXT)
        if not ctx.may_write():
            raise ToolFailed(STOPPED_TEXT)
        added = prints.learn(pid, rows)
        total = sum(learned for _, learned in prints.sample_counts(pid).values())
        return (f"Added {added} of your turns as voice samples; "
                f"you now have {total} learned samples.")

    def forget(args: dict, ctx: ToolContext) -> str:
        match = _known_match(ctx)
        since = None
        if args["scope"] == "today":
            since = datetime.fromtimestamp(clock()).astimezone().replace(
                hour=0, minute=0, second=0, microsecond=0)
        if not ctx.may_write():
            raise ToolFailed(STOPPED_TEXT)
        removed = prints.forget_learned(match.best_person_id, since)
        return f"Forgot {removed} learned voice samples; your three readings are kept."

    tools = [
        Tool("voice_id_status",
             "Report how well voice ID recognised the speaker this turn, their sample counts and match levels.",
             _EMPTY, status, note="checked voice ID"),
        Tool("start_voice_enrolment",
             "Start voice enrolment: three spoken sentences so Friday learns a voice. "
             "Use person 'me' for the speaker, or a first name to introduce someone else.",
             {"type": "object",
              "properties": {"person": {"type": "string", "description": "'me' or a first name"},
                             "relationship": {"type": "string", "description": "e.g. daughter"}},
              "required": ["person"]},
             start_enrolment, changes_state=True, note="updated voice ID"),
        Tool("learn_voice_from_conversation",
             "Add the speaker's clear turns from this conversation as extra voice samples.",
             _EMPTY, learn, changes_state=True, note="updated voice ID"),
        Tool("forget_learned_voice",
             "Delete the speaker's learned voice samples, from today only or all of them.",
             {"type": "object",
              "properties": {"scope": {"type": "string", "enum": ["today", "all"]}},
              "required": ["scope"]},
             forget, changes_state=True, note="updated voice ID"),
    ]
    tools.extend(level_tools(levels, people_name=people_name))
    return tools
