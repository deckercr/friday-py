from dataclasses import dataclass


@dataclass(frozen=True)
class Visibility:
    """Which memory layers a speaker may see."""

    person_ids: tuple[int, ...]
    household: bool
    friday: bool


def visible_layers(speaker_id: int | None) -> Visibility:
    """An identified speaker sees their own, the household's and Friday's facts;
    an unknown speaker sees only Friday's."""
    if speaker_id is None:
        return Visibility(person_ids=(), household=False, friday=True)
    return Visibility(person_ids=(speaker_id,), household=True, friday=True)
