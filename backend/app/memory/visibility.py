from dataclasses import dataclass


@dataclass(frozen=True)
class Visibility:
    """Which memory layers a speaker may see."""

    person_ids: tuple[int, ...]
    household: bool
    friday: bool


def visible_layers(speaker_id: int | None, tier: str = "strong", family: bool = True,
                   household_carry: bool = False, own_voice: bool = False) -> Visibility:
    """Strong: own private facts, plus the household's for family. Guest: own only.
    A short phrase in their own voice (own_voice) sees the same.
    In-between, unknown or no speaker: only Friday's facts, and the household's
    for a short turn right after a family member's own (household_carry)."""
    if speaker_id is not None and own_voice:
        return Visibility(person_ids=(speaker_id,), household=family, friday=True)
    if speaker_id is None or tier not in ("strong", "guest"):
        return Visibility(person_ids=(), household=household_carry, friday=True)
    if tier == "guest":
        return Visibility(person_ids=(speaker_id,), household=False, friday=True)
    return Visibility(person_ids=(speaker_id,), household=family, friday=True)
