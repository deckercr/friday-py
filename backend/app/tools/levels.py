"""Tools to tune voice match levels: propose, confirm on a later turn, undo."""
import logging
import time
from dataclasses import dataclass
from typing import Callable

from app.memory.archive import PRIMARY_PERSON_ID
from app.memory.voicelevels import DEFAULT_BETWEEN, DEFAULT_STRONG
from app.tools import Tool, ToolContext, ToolFailed

MAX_STEP = 0.05
CEILING = 0.95
GAP = 0.05
FLOOR_MARGIN = 0.05
AVERAGE_MARGIN = 0.05
EXPIRES_SECONDS = 120
_EPS = 1e-9

NOT_CONFIRMED_TEXT = "I couldn't confirm your voice this time; please say it again."
STOPPED_TEXT = "Stopped."
logger = logging.getLogger(__name__)
_LEVEL_NAMES = {"strong": "strong", "between": "in-between"}
_SCOPE = {"type": "string", "enum": ["mine", "household"]}


@dataclass(frozen=True)
class Proposal:
    id: str
    scope_person_id: int | None
    level: str
    value: float
    old: float
    turn_no: int
    at: float


def _r(x: float) -> float:
    return round(x, 2)


def _current(levels, scope_person_id: int | None):
    return levels.household() if scope_person_id is None else levels.for_person(scope_person_id)


def _lowering_problem(levels, scope_person_id: int | None, value: float,
                      level: str = "strong") -> str | None:
    """Reason a lowering to `value` is refused, or None. Until another voice
    has been measured a level may still come back down to its starting
    default, never below it."""
    start = DEFAULT_STRONG if level == "strong" else DEFAULT_BETWEEN
    if scope_person_id is None:
        inheritors = levels.inheriting()
        floors = [levels.floor(p) for p in inheritors] if inheritors else [levels.household_floor()]
    else:
        floors = [levels.floor(scope_person_id)]
    for floor in floors:
        if floor is None:
            if _r(value) >= _r(start) - _EPS:
                continue
            return (f"Until another voice has been measured, the {_LEVEL_NAMES[level]} level "
                    f"can't go below its starting {start:.2f}.")
        if _r(value) < _r(floor + FLOOR_MARGIN) - _EPS:
            return (f"That would sit too close to another voice, which reached {floor:.2f}; "
                    f"it can't go below {_r(floor + FLOOR_MARGIN):.2f}.")
    return None


def _raising_problem(levels, scope_person_id: int | None, value: float) -> str | None:
    people = levels.inheriting() if scope_person_id is None else [scope_person_id]
    for pid in people:
        average = levels.recent_average(pid)
        if average is None:
            return "The strong level can only be raised once there are recent matches to judge by."
        if _r(value) > _r(average - AVERAGE_MARGIN) + _EPS:
            return (f"Recent matches average {average:.2f}; "
                    f"the strong level can't go above {_r(average - AVERAGE_MARGIN):.2f}.")
    return None


def check_change(levels, scope_person_id: int | None, level: str, value: float) -> str | None:
    """None when the change is allowed, else the reason, as a sentence."""
    current = _current(levels, scope_person_id)
    old = getattr(current, level)
    value = _r(value)
    if _r(abs(value - old)) > MAX_STEP + _EPS:
        return f"A level can only move by {MAX_STEP:.2f} at a time."
    if value > CEILING + _EPS:
        return f"A level can't go above {CEILING:.2f}."
    if value < 0:
        return "A level can't be negative."
    strong = value if level == "strong" else current.strong
    between = value if level == "between" else current.between
    if _r(strong) < _r(between + GAP) - _EPS:
        return f"The strong level must stay at least {GAP:.2f} above the in-between level."
    if value < _r(old) - _EPS:
        return _lowering_problem(levels, scope_person_id, value, level)
    if value > _r(old) + _EPS and level == "strong":
        return _raising_problem(levels, scope_person_id, value)
    return None


def allowed_range(levels, scope_person_id: int | None, level: str) -> tuple[float, float]:
    """The lowest and highest value check_change allows for one level right now,
    found in 0.01 steps out from the current value (at most MAX_STEP each way)."""
    old = _r(getattr(_current(levels, scope_person_id), level))
    lo = hi = old
    steps = round(MAX_STEP / 0.01)
    for n in range(1, steps + 1):
        if check_change(levels, scope_person_id, level, old - n * 0.01) is not None:
            break
        lo = _r(old - n * 0.01)
    for n in range(1, steps + 1):
        if check_change(levels, scope_person_id, level, old + n * 0.01) is not None:
            break
        hi = _r(old + n * 0.01)
    return lo, hi


def _check_restore(levels, scope_person_id: int | None, restored: dict[str, float]) -> str | None:
    current = _current(levels, scope_person_id)
    restored = {level: _r(v) for level, v in restored.items()}
    strong = restored.get("strong", _r(current.strong))
    between = restored.get("between", _r(current.between))
    if strong < _r(between + GAP) - _EPS:
        return f"Putting that back would leave strong less than {GAP:.2f} above in-between."
    for level, value in restored.items():
        if value < _r(getattr(current, level)) - _EPS:
            problem = _lowering_problem(levels, scope_person_id, value, level)
            if problem:
                return problem
    return None


def level_tools(levels, clock: Callable[[], float] = time.monotonic,
                people_name: Callable[[int], str | None] | None = None) -> list[Tool]:
    counter = [0]

    def name_of(pid: int) -> str:
        found = people_name(pid) if people_name else None
        return found or ("the admin" if pid == PRIMARY_PERSON_ID else "that person")

    def scope_for(args: dict, pid: int) -> int | None:
        if args.get("scope", "mine") == "household":
            if pid != PRIMARY_PERSON_ID:
                raise ToolFailed("Only the admin can change the household default.")
            return None
        return pid

    def propose(args: dict, ctx: ToolContext) -> str:
        match = confirming_voice(ctx)
        pid = match.best_person_id
        scope = scope_for(args, pid)
        level, raw = args["level"], float(args["value"])
        # She talks in percent and sometimes sends 51 for 0.51.
        value = _r(raw / 100 if raw > 1 else raw)
        logger.info("propose_match_level asked: %s %s -> %.2f (sent %s), %s", level,
                    "household" if scope is None else f"person {scope}", value, raw,
                    "speaker " + str(pid))
        reason = check_change(levels, scope, level, value)
        if reason:
            raise ToolFailed(reason)
        old = _r(getattr(_current(levels, scope), level))
        counter[0] += 1
        # A draft that hasn't committed yet will own the next turn number.
        pending_turn = ctx.draft and not getattr(ctx.session, "committed_this_turn", True)
        stamp = ctx.session.turn_no + (1 if pending_turn else 0)
        proposal = Proposal(f"p{counter[0]}", scope, level, value, old, stamp, clock())
        ctx.session.pending = proposal
        whose = "the household's" if scope is None else "your"
        return (f"Proposed: {whose} {_LEVEL_NAMES[level]} level from {old:.2f} to {value:.2f} "
                f"(id {proposal.id}). Ask them to confirm on their next turn; "
                "it expires in 2 minutes.")

    def confirming_voice(ctx: ToolContext):
        """This turn's voice; when it was too short to score (a quick "Yes, do
        it"), the session's latest scored voice from the last 2 minutes."""
        match = ctx.speaker() if ctx.speaker else None
        if match is not None and match.reason == "too_short" and not match.someone_elses and ctx.session is not None:
            earlier = getattr(ctx.session, "previous_voice", None)
            match = earlier(EXPIRES_SECONDS) if earlier is not None else None
        if match is None or not match.known or match.best_person_id is None:
            raise ToolFailed(NOT_CONFIRMED_TEXT)
        return match

    def confirm(args: dict, ctx: ToolContext) -> str:
        session = ctx.session
        proposal = getattr(session, "pending", None)
        # One proposal waits per session; the id is not needed (she guesses ones
        # like "pending" or "last", since results stay within the turn they came in).
        if proposal is None:
            raise ToolFailed("Nothing is waiting to confirm: no change has been proposed yet. "
                             "Call propose_match_level first, then ask them to confirm.")
        if session.turn_no <= proposal.turn_no:
            raise ToolFailed("Please confirm on your next turn.")
        if clock() - proposal.at > EXPIRES_SECONDS:
            session.pending = None
            raise ToolFailed("That proposal has expired.")
        match = confirming_voice(ctx)
        logger.info("confirm_match_level asked: %s %s -> %.2f, speaker %s", proposal.level,
                    "household" if proposal.scope_person_id is None
                    else f"person {proposal.scope_person_id}", proposal.value, match.best_person_id)
        owner = PRIMARY_PERSON_ID if proposal.scope_person_id is None else proposal.scope_person_id
        if match.best_person_id != owner:
            raise ToolFailed(f"Only {name_of(owner)} can confirm that.")
        reason = check_change(levels, proposal.scope_person_id, proposal.level, proposal.value)
        if reason:
            raise ToolFailed(reason)
        values = {proposal.level: proposal.value}
        if proposal.scope_person_id is not None:
            current = levels.for_person(proposal.scope_person_id)
            for other in ("strong", "between"):
                values.setdefault(other, _r(getattr(current, other)))
        if not ctx.may_write():
            raise ToolFailed(STOPPED_TEXT)
        was = _r(getattr(_current(levels, proposal.scope_person_id), proposal.level))
        levels.apply(proposal.scope_person_id, values, changed_by=match.best_person_id)
        session.pending = None
        session.level_changed_at = clock()
        whose = "the household's" if proposal.scope_person_id is None else "your"
        return (f"Done: {whose} {_LEVEL_NAMES[proposal.level]} level is now {proposal.value:.2f} "
                f"(was {was:.2f}).")

    def undo(args: dict, ctx: ToolContext) -> str:
        logger.info("undo_match_level asked: scope %s", args.get("scope", "mine"))
        match = ctx.speaker() if ctx.speaker else None
        if match is not None and match.reason == "too_short" and not match.someone_elses and ctx.session is not None:
            # A quick "undo that": the session's latest scored voice, as for confirm.
            earlier = getattr(ctx.session, "previous_voice", None)
            match = earlier(EXPIRES_SECONDS) if earlier is not None else None
        if (match is None or match.reason != "scored" or match.best_person_id is None
                or match.best_score is None):
            raise ToolFailed(NOT_CONFIRMED_TEXT)
        pid = match.best_person_id
        scope = scope_for(args, pid)
        owner = PRIMARY_PERSON_ID if scope is None else scope
        rows = levels.last_change(scope)
        if not rows:
            raise ToolFailed("There's no level change to undo.")
        group = rows[0].change_group
        restored = {r.level: r.old_value for r in rows}
        if scope is not None and not levels.has_other_changes(scope, group):
            # Their last own change: they go back to inheriting today's household values.
            base = levels.household()
            restored = {level: getattr(base, level) for level in restored}
        owner_levels = levels.for_person(owner)
        strong_now = owner_levels.strong
        if scope is None and owner_levels.own:
            # The admin's own levels were never touched by a household change.
            strong_before = strong_now
        else:
            strong_before = restored.get("strong", strong_now)
        if match.best_score < min(strong_now, strong_before) - _EPS:
            raise ToolFailed(NOT_CONFIRMED_TEXT)
        reason = _check_restore(levels, scope, restored)
        if reason:
            raise ToolFailed(reason)
        if not ctx.may_write():
            raise ToolFailed(STOPPED_TEXT)
        levels.undo(group)
        if ctx.session is not None:
            ctx.session.level_changed_at = clock()
        whose = "the household's" if scope is None else "your"
        return "Undone: " + ", ".join(
            f"{whose} {_LEVEL_NAMES[level]} level is back to {value:.2f}" for level, value in restored.items()) + "."

    return [
        Tool("propose_match_level",
             "Propose a small change to the speaker's voice match level. Nothing changes until "
             "they confirm on their next turn with confirm_match_level.",
             {"type": "object",
              "properties": {"level": {"type": "string", "enum": ["strong", "between"]},
                             "value": {"type": "number",
                                       "description": "A fraction from 0 to 1, e.g. 0.51 for 51%."},
                             "scope": _SCOPE},
              "required": ["level", "value"]},
             propose, note="checked voice levels", proposes=True),
        Tool("confirm_match_level",
             "Confirm the pending match level proposal (shown as 'Waiting for confirmation'), "
             "on a later turn than it was proposed.",
             {"type": "object", "properties": {"id": {"type": "string",
                                                      "description": "Optional; not needed."}}},
             confirm, changes_state=True, note="updated voice levels"),
        Tool("undo_match_level",
             "Undo the speaker's most recent match level change.",
             {"type": "object", "properties": {"scope": _SCOPE}},
             undo, changes_state=True, note="updated voice levels"),
    ]
