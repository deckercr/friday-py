from room import Room
from wake_listener import WakeWordListener

from tests.test_wake_listener import FakeWakeModel, TurnRecorder, _chunk


def _room(noise, level=None):
    room = Room()
    for _ in range(100):
        room.hear(noise)
    room.level = level
    return room


def test_a_quiet_room_keeps_the_old_limit():
    assert Room().limit == 300 and _room(150).limit == 300 and _room(150, 4000).limit == 300


def test_a_tv_raises_the_limit_but_never_past_half_of_the_persons_voice():
    assert _room(1000).limit == 1500
    assert _room(1000, 5000).limit == 1800
    assert _room(700, 3000).limit == 1200
    assert _room(700, 11000).limit == 1800  # a soft "yes" is over it
    assert _room(1500, 5000).limit == 2250
    assert _room(1000, 2400).limit == 1200
    assert _room(1000, 400).limit == 300
    assert _room(9000).limit == 3000


def test_the_level_follows_who_talks_and_starts_over_when_she_is_called():
    room = Room()
    room.talked([100, 4000, 4000], 300)
    assert room.level == 4000
    room.talked([2000], 300)
    assert room.level == 3000
    room.talked([1000], 300, fresh=True)
    assert room.level == 1000
    room.talked([10], 300)
    assert room.level == 1000


def _listener(recorder, model=None, **kwargs):
    return WakeWordListener(wake_models=[model or FakeWakeModel(trigger_on_call=101)], **recorder.callbacks(), **kwargs)


def test_with_a_tv_on_the_turn_ends_when_the_person_stops():
    turns = TurnRecorder()
    listener = _listener(turns)
    for _ in range(100):
        listener.process_chunk(_chunk(1000))
    listener.process_chunk(_chunk(4000))       # her name
    assert listener.state == "recording" and listener.turn_limit == 1600
    for _ in range(12):
        listener.process_chunk(_chunk(4000))
    for _ in range(51):
        listener.process_chunk(_chunk(1000))   # only the TV
    assert turns.ends == [(1, True)] and listener.room.level == 4000


def test_the_tv_starts_no_follow_up_and_no_barge_in_but_the_person_does():
    turns, barged = TurnRecorder(), []
    listener = _listener(turns, FakeWakeModel(), on_barge_in=lambda: barged.append(1))
    for _ in range(100):
        listener.process_chunk(_chunk(1000))
    listener.room.level = 4000
    listener.mark_sending_finished()
    for _ in range(50):
        listener.process_chunk(_chunk(1000))
    assert listener.state == "conversation" and not turns.starts
    listener.begin_typed_turn()
    listener.set_playing(True)
    for _ in range(50):
        listener.process_chunk(_chunk(1000))
    assert not barged
    for _ in range(2):  # a "stop" is no longer
        listener.process_chunk(_chunk(4000))
    assert barged == [1] and listener.barge_in_waits


def test_a_quiet_room_still_needs_a_longer_sound():
    turns = TurnRecorder()
    listener = _listener(turns, FakeWakeModel())
    listener.mark_sending_finished()
    for loud in (4000, 4000, 4000, 0):
        listener.process_chunk(_chunk(loud))
    assert not turns.starts


def test_her_name_in_a_follow_up_is_told_once():
    called, turns = [], TurnRecorder()
    listener = _listener(turns, FakeWakeModel(trigger_on_call=6), on_called=called.append)
    listener.mark_sending_finished()
    for _ in range(12):
        listener.process_chunk(_chunk(4000))
    assert turns.starts[0][1] is True and called == [1]


def test_her_name_over_her_reply_interrupts_at_once_however_quiet():
    turns, barged = TurnRecorder(), []
    listener = _listener(turns, FakeWakeModel(trigger_on_call=1), on_barge_in=lambda: barged.append(1))
    listener.begin_typed_turn()
    listener.set_playing(True)
    listener.process_chunk(_chunk(100))
    assert barged == [1] and listener.barge_in_called and not listener.barge_in_waits


def test_her_name_over_her_reply_goes_with_the_turn():
    called, turns = [], TurnRecorder()
    listener = _listener(turns, FakeWakeModel(trigger_on_call=1), on_called=called.append)
    listener.room.level = 8000
    listener.begin_typed_turn()
    listener.set_playing(True)
    for _ in range(12):
        listener.process_chunk(_chunk(2000))
    assert turns.starts[0][1] is True and called == [1]
    listener.turn_ended(1, False)
    assert listener.room.level == 2000  # somebody else's loudness no longer counts


def test_her_own_voice_is_not_the_rooms_noise():
    listener = _listener(TurnRecorder(), FakeWakeModel())
    listener.room.level = 4000
    listener.begin_typed_turn()
    listener.set_playing(True)
    for _ in range(400):
        listener.process_chunk(_chunk(280))
    assert listener.room.limit == 300


def test_somebody_softer_who_says_her_name_over_her_reply_is_heard():
    turns = TurnRecorder()
    listener = _listener(turns, FakeWakeModel(trigger_on_call=3))
    listener.room = _room(1000, 8000)
    listener.begin_typed_turn()
    listener.set_playing(True)
    for _ in range(60):
        listener.process_chunk(_chunk(1200))
    assert turns.starts[0][1] is True and listener.turn_limit == 600
    assert turns.ends == []  # it isn't cancelled as too quiet


def test_the_last_of_a_failed_reply_is_not_the_rooms_noise():
    listener = _listener(TurnRecorder(), FakeWakeModel())
    listener.begin_typed_turn()
    listener.set_playing(True)
    listener.set_draining(True)
    listener.set_playing(False)
    for _ in range(100):
        listener.process_chunk(_chunk(1000))
    assert listener.room.limit == 300
    listener.set_draining(False)
    for _ in range(100):
        listener.process_chunk(_chunk(1000))
    assert listener.room.limit == 1500


def test_called_goes_out_in_its_place_in_the_turn():
    from turn_outbox import CALLED, END, TurnOutbox
    outbox = TurnOutbox(3, True, 0, 0.3)
    outbox.put_audio(b"a")
    outbox.put_called()
    outbox.put_audio(b"b")
    outbox.end(True)
    assert [outbox.get(0) for _ in range(4)] == [b"a", CALLED, b"b", END]
