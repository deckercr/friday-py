import pytest

from app.activity import TurnActivity


def test_busy_only_inside_a_turn():
    activity = TurnActivity()
    assert not activity.busy()
    with activity.turn():
        assert activity.busy()
    assert not activity.busy()


def test_overlapping_turns_stay_busy_until_both_end():
    activity = TurnActivity()
    with activity.turn():
        with activity.turn():
            assert activity.busy()
        assert activity.busy()
    assert not activity.busy()


def test_quiet_for_counts_from_the_last_turn_end():
    now = [100.0]
    activity = TurnActivity(clock=lambda: now[0])
    assert activity.quiet_for(5)
    with activity.turn():
        now[0] += 10
        assert not activity.quiet_for(5)
    now[0] += 4
    assert not activity.quiet_for(5)
    now[0] += 1
    assert activity.quiet_for(5)


def test_turn_ends_even_when_the_body_raises():
    activity = TurnActivity()
    with pytest.raises(RuntimeError):
        with activity.turn():
            raise RuntimeError("boom")
    assert not activity.busy()
