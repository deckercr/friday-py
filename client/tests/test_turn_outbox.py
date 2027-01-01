import threading
import time

from turn_outbox import CANCEL, END, TurnOutbox


def _outbox():
    return TurnOutbox(turn_id=3, follow_up=True, pre_roll_bytes=4, pre_roll_voiced_seconds=0.32)


def test_fields_are_kept():
    outbox = _outbox()
    assert (outbox.turn_id, outbox.follow_up, outbox.pre_roll_bytes, outbox.pre_roll_voiced_seconds) == (
        3,
        True,
        4,
        0.32,
    )


def test_items_come_out_in_order():
    outbox = _outbox()
    outbox.put_audio(b"\x01\x01")
    outbox.put_audio(b"\x02\x02")
    outbox.end(send=True)

    assert [outbox.get(0.1) for _ in range(3)] == [b"\x01\x01", b"\x02\x02", END]


def test_end_twice_keeps_the_first():
    outbox = _outbox()
    outbox.end(send=True)
    outbox.end(send=False)
    outbox.put_audio(b"\x01\x01")  # nothing goes in after the end

    assert outbox.get(0.1) is END
    assert outbox.get(0.01) is None


def test_cancel_is_queued_for_end_without_send():
    outbox = _outbox()
    outbox.put_audio(b"\x01\x01")
    outbox.end(send=False)

    assert [outbox.get(0.1), outbox.get(0.1)] == [b"\x01\x01", CANCEL]


def test_get_times_out_with_none():
    assert _outbox().get(0.01) is None


def test_close_wakes_a_blocked_get_with_none():
    outbox = _outbox()
    results = []
    getter = threading.Thread(target=lambda: results.append(outbox.get(5.0)))
    getter.start()
    time.sleep(0.05)
    started = time.monotonic()
    outbox.close()
    getter.join(1.0)

    assert results == [None]
    assert time.monotonic() - started < 1.0
    assert outbox.closed


def test_close_drops_what_is_left():
    outbox = _outbox()
    outbox.put_audio(b"\x01\x01")
    outbox.close()
    outbox.put_audio(b"\x02\x02")

    assert outbox.get(0.01) is None


def test_cancelled_before_start_after_end_false_with_no_get():
    outbox = _outbox()
    outbox.put_audio(b"\x01\x01")
    outbox.end(send=False)

    assert outbox.cancelled_before_start() is True


def test_not_cancelled_before_start_once_a_get_happened():
    outbox = _outbox()
    outbox.put_audio(b"\x01\x01")
    outbox.get(0.1)
    outbox.end(send=False)

    assert outbox.cancelled_before_start() is False


def test_not_cancelled_before_start_when_sent_or_still_open():
    sent = _outbox()
    sent.end(send=True)
    assert sent.cancelled_before_start() is False
    assert _outbox().cancelled_before_start() is False


def test_cancelled_only_after_end_without_send():
    cancelled, sent, open_ = _outbox(), _outbox(), _outbox()
    cancelled.end(send=False)
    cancelled.get(timeout=0)               # cancelled stays true once it is on its way
    sent.end(send=True)
    assert cancelled.cancelled is True
    assert sent.cancelled is False
    assert open_.cancelled is False
