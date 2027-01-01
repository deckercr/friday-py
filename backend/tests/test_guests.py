from datetime import datetime, timedelta, timezone

from app.guests import GuestTracker

AT = datetime(2026, 12, 23, 12, 0, tzinfo=timezone.utc)


def vec(i, j=None):
    v = [0.0] * 8
    v[i] = 1.0
    if j is not None:
        v[j] = 0.3
    return v


def test_two_similar_unknown_turns_of_five_seconds_make_a_guest():
    t = GuestTracker()
    assert t.add(1, AT, "tray", vec(0), 2.0) is None
    cluster = t.add(1, AT + timedelta(seconds=30), "tray", vec(0, 1), 3.0)
    assert [c[0] for c in cluster] == [AT, AT + timedelta(seconds=30)]
    # forgotten once returned
    assert t.add(1, AT + timedelta(seconds=60), "tray", vec(0), 6.0) is None


def test_one_long_unknown_turn_is_not_enough():
    t = GuestTracker()
    assert t.add(1, AT, "tray", vec(0), 30.0) is None


def test_two_short_turns_under_five_seconds_are_not_enough():
    t = GuestTracker()
    t.add(1, AT, "tray", vec(0), 2.0)
    assert t.add(1, AT, "tray", vec(0), 2.0) is None


def test_dissimilar_unknown_voices_stay_separate():
    t = GuestTracker()
    assert t.add(1, AT, "tray", vec(0), 4.0) is None
    assert t.add(1, AT, "tray", vec(1), 4.0) is None
    assert t.add(1, AT, "tray", vec(2), 4.0) is None


def test_a_new_conversation_clears_the_clusters():
    t = GuestTracker()
    t.add(1, AT, "tray", vec(0), 4.0)
    assert t.add(2, AT, "tray", vec(0), 4.0) is None
