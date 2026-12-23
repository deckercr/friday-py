from dataclasses import dataclass


@dataclass(frozen=True)
class Visibility:
    """Which memory layers a speaker may see."""

    person_ids: tuple[int, ...]
    household: bool
    friday: bool


def visible_layers(speaker_id: int | None, tier: str = "strong", family: bool = True) -> Visibility:
    """Strong: own private facts, plus the household's for family. Guest: own only.
    In-between, unknown or no speaker: only Friday's facts."""
    if speaker_id is None or tier not in ("strong", "guest"):
        return Visibility(person_ids=(), household=False, friday=True)
    if tier == "guest":
        return Visibility(person_ids=(speaker_id,), household=False, friday=True)
    return Visibility(person_ids=(speaker_id,), household=family, friday=True)
