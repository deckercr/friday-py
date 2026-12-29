from wake_listener import WakeWordListener

SAMPLE_RATE = 16000
CHUNK_SAMPLES = 1280  # 80ms


def _chunk(amplitude: int, num_samples: int = CHUNK_SAMPLES) -> bytes:
    """A synthetic int16 mono chunk of constant amplitude (RMS == amplitude)."""
    import numpy as np
    return np.full(num_samples, amplitude, dtype=np.int16).tobytes()


class FakeWakeModel:
    """Scores 1.0 on its Nth call (1-indexed), 0.0 on every other call."""

    def __init__(self, trigger_on_call=None):
        self._trigger_on_call = trigger_on_call
        self.calls = 0
        self.reset_calls = 0

    def score(self, chunk: bytes) -> float:
        self.calls += 1
        return 1.0 if self._trigger_on_call == self.calls else 0.0

    def reset(self) -> None:
        self.reset_calls += 1


class TurnRecorder:
    """Records the listener's streaming callbacks. `sent` lists (audio,
    follow_up) for each turn the listener itself ended with send=True, the
    audio being the pre-roll plus every streamed chunk."""

    def __init__(self):
        self.starts = []  # (turn_id, follow_up, pre_roll, pre_roll_voiced_seconds)
        self.chunks = []  # (turn_id, chunk)
        self.ends = []    # (turn_id, send)

    def callbacks(self):
        return {
            "on_turn_start": lambda turn_id, follow_up, pre_roll, voiced: self.starts.append(
                (turn_id, follow_up, pre_roll, voiced)
            ),
            "on_turn_audio": lambda turn_id, chunk: self.chunks.append((turn_id, chunk)),
            "on_turn_end_local": lambda turn_id, send: self.ends.append((turn_id, send)),
        }

    def audio(self, turn_id):
        start = next(s for s in self.starts if s[0] == turn_id)
        return start[2] + b"".join(chunk for tid, chunk in self.chunks if tid == turn_id)

    @property
    def sent(self):
        follow_ups = {s[0]: s[1] for s in self.starts}
        return [(self.audio(tid), follow_ups[tid]) for tid, send in self.ends if send]

    def clear(self):
        self.ends.clear()


def test_ignores_chunks_below_wake_threshold():
    listener = WakeWordListener(
        wake_models=[FakeWakeModel()], **TurnRecorder().callbacks()
    )

    listener.process_chunk(_chunk(0))

    assert listener.state == "listening"


def test_wake_word_trigger_starts_recording():
    listener = WakeWordListener(
        wake_models=[FakeWakeModel(trigger_on_call=1)],
        **TurnRecorder().callbacks(),
    )

    listener.process_chunk(_chunk(0))

    assert listener.state == "recording"


def test_pre_roll_is_prepended_when_recording_starts():
    turns = TurnRecorder()
    chunk_seconds = CHUNK_SAMPLES / SAMPLE_RATE
    listener = WakeWordListener(
        wake_models=[FakeWakeModel(trigger_on_call=2)],
        **turns.callbacks(),
        pre_roll_seconds=chunk_seconds * 2,   # keep the 2 most recent chunks
        max_utterance_seconds=chunk_seconds,  # end immediately once recording starts
        min_utterance_seconds=0.0,
    )
    pre_roll_chunk = _chunk(111)
    trigger_chunk = _chunk(222)

    listener.process_chunk(pre_roll_chunk)  # listening: buffered into pre-roll
    listener.process_chunk(trigger_chunk)   # triggers -> recording -> already at max duration -> sends

    assert turns.starts == [(1, False, pre_roll_chunk + trigger_chunk, 0.0)]
    assert turns.ends == [(1, True)]


def test_silence_hangover_ends_utterance_and_delivers_audio():
    turns = TurnRecorder()
    chunk_seconds = CHUNK_SAMPLES / SAMPLE_RATE
    listener = WakeWordListener(
        wake_models=[FakeWakeModel(trigger_on_call=1)],
        **turns.callbacks(),
        silence_rms_threshold=100,
        silence_hangover_seconds=chunk_seconds * 2,
        min_utterance_seconds=0.0,
    )

    listener.process_chunk(_chunk(0))     # triggers wake word -> recording
    listener.process_chunk(_chunk(5000))  # loud speech chunk
    listener.process_chunk(_chunk(0))     # silence chunk 1
    listener.process_chunk(_chunk(0))     # silence chunk 2 -> hangover reached

    assert listener.state == "sending"
    assert len(turns.sent) == 1


def test_loud_chunk_resets_silence_timer():
    turns = TurnRecorder()
    chunk_seconds = CHUNK_SAMPLES / SAMPLE_RATE
    listener = WakeWordListener(
        wake_models=[FakeWakeModel(trigger_on_call=1)],
        **turns.callbacks(),
        silence_rms_threshold=100,
        silence_hangover_seconds=chunk_seconds * 2,
    )

    listener.process_chunk(_chunk(0))     # trigger -> recording
    listener.process_chunk(_chunk(0))     # silence chunk 1
    listener.process_chunk(_chunk(5000))  # loud -> resets silence timer
    listener.process_chunk(_chunk(0))     # silence chunk 1 (again, not 2 in a row)

    assert listener.state == "recording"
    assert turns.sent == []


def test_max_duration_forces_end_even_without_silence():
    turns = TurnRecorder()
    chunk_seconds = CHUNK_SAMPLES / SAMPLE_RATE
    listener = WakeWordListener(
        wake_models=[FakeWakeModel(trigger_on_call=1)],
        **turns.callbacks(),
        max_utterance_seconds=chunk_seconds * 2,
        min_utterance_seconds=0.0,
    )

    listener.process_chunk(_chunk(0))     # trigger -> recording
    listener.process_chunk(_chunk(5000))  # loud, non-silent, but hits max duration

    assert listener.state == "sending"
    assert len(turns.sent) == 1


def test_short_utterance_below_min_duration_is_dropped_silently():
    turns = TurnRecorder()
    chunk_seconds = CHUNK_SAMPLES / SAMPLE_RATE
    listener = WakeWordListener(
        wake_models=[FakeWakeModel(trigger_on_call=1)],
        **turns.callbacks(),
        max_utterance_seconds=chunk_seconds,  # ends after just 1 chunk
        min_utterance_seconds=1.0,            # far longer than what gets recorded
    )

    listener.process_chunk(_chunk(0))  # trigger -> recording -> immediately hits max duration

    assert listener.state == "listening"
    assert turns.sent == []


def test_sending_state_ignores_further_scoring_until_marked_finished():
    chunk_seconds = CHUNK_SAMPLES / SAMPLE_RATE
    model = FakeWakeModel(trigger_on_call=1)
    listener = WakeWordListener(
        wake_models=[model],
        **TurnRecorder().callbacks(),
        max_utterance_seconds=chunk_seconds,
        min_utterance_seconds=0.0,
    )
    listener.process_chunk(_chunk(0))  # triggers, immediately ends (max duration) -> sending
    assert listener.state == "sending"
    calls_before = model.calls

    listener.process_chunk(_chunk(0))  # must be ignored while sending

    assert listener.state == "sending"
    assert model.calls == calls_before

    listener.mark_sending_finished()

    assert listener.state == "conversation"  # an answer opens the conversation window


def test_mark_sending_finished_resets_wake_models():
    chunk_seconds = CHUNK_SAMPLES / SAMPLE_RATE
    model = FakeWakeModel(trigger_on_call=1)
    listener = WakeWordListener(
        wake_models=[model],
        **TurnRecorder().callbacks(),
        max_utterance_seconds=chunk_seconds,
        min_utterance_seconds=0.0,
    )
    listener.process_chunk(_chunk(0))  # triggers, immediately ends (max duration) -> sending
    assert listener.state == "sending"
    assert model.reset_calls == 0

    listener.mark_sending_finished()

    assert listener.state == "conversation"  # an answer opens the conversation window
    assert model.reset_calls == 1


def test_min_duration_drop_path_resets_wake_models():
    turns = TurnRecorder()
    chunk_seconds = CHUNK_SAMPLES / SAMPLE_RATE
    model = FakeWakeModel(trigger_on_call=1)
    listener = WakeWordListener(
        wake_models=[model],
        **turns.callbacks(),
        max_utterance_seconds=chunk_seconds,  # ends after just 1 chunk
        min_utterance_seconds=1.0,            # far longer than what gets recorded
    )

    listener.process_chunk(_chunk(0))  # trigger -> recording -> immediately hits max duration -> dropped

    assert listener.state == "listening"
    assert turns.sent == []
    assert model.reset_calls == 1


def test_bare_wake_word_with_no_follow_up_speech_is_dropped_at_realistic_defaults():
    """Regression test for the min-duration guard being dead code at the
    shipped defaults: a loud wake-word trigger chunk followed immediately by
    enough silence to end the utterance (no real follow-up speech) must
    still be dropped, because only *voiced* time counts toward the minimum
    duration - not total buffered time (pre-roll + silence hangover alone
    exceeds min_utterance_seconds at the shipped defaults).
    """
    turns = TurnRecorder()
    listener = WakeWordListener(
        wake_models=[FakeWakeModel(trigger_on_call=1)],
        **turns.callbacks(),
        # pre_roll_seconds, silence_hangover_seconds, min_utterance_seconds
        # intentionally left at their real-world defaults.
    )

    listener.process_chunk(_chunk(5000))  # loud trigger chunk ("Friday" itself)
    assert listener.state == "recording"

    # Enough consecutive silent chunks to reach the default hangover.
    import math

    from wake_listener import LOCAL_FALLBACK_SILENCE_SECONDS

    for _ in range(math.ceil(LOCAL_FALLBACK_SILENCE_SECONDS / 0.08) + 1):
        listener.process_chunk(_chunk(0))

    assert listener.state == "listening"
    assert turns.sent == []


def test_on_state_change_fires_for_each_transition():
    chunk_seconds = CHUNK_SAMPLES / SAMPLE_RATE
    seen = []
    listener = WakeWordListener(
        wake_models=[FakeWakeModel(trigger_on_call=1)],
        **TurnRecorder().callbacks(),
        on_state_change=seen.append,
        max_utterance_seconds=chunk_seconds,
        min_utterance_seconds=0.0,
    )

    listener.process_chunk(_chunk(0))  # listening -> recording -> sending
    listener.mark_sending_finished()   # sending -> listening

    assert seen == ["recording", "sending", "conversation"]


def test_state_restored_to_listening_when_utterance_dispatch_raises():
    chunk_seconds = CHUNK_SAMPLES / SAMPLE_RATE
    model = FakeWakeModel(trigger_on_call=1)

    def _raising_callback(turn_id, send):
        raise RuntimeError("boom")

    listener = WakeWordListener(
        wake_models=[model],
        on_turn_start=lambda turn_id, follow_up, pre_roll, voiced: None,
        on_turn_audio=lambda turn_id, chunk: None,
        on_turn_end_local=_raising_callback,
        max_utterance_seconds=chunk_seconds,
        min_utterance_seconds=0.0,
    )

    try:
        listener.process_chunk(_chunk(0))  # trigger -> recording -> sending -> callback raises
        raised = False
    except RuntimeError:
        raised = True

    assert raised
    assert listener.state == "listening"
    assert model.reset_calls == 1


def test_discarded_recording_is_reported_with_its_measurements():
    events = []
    listener = WakeWordListener(
        wake_models=[FakeWakeModel(trigger_on_call=1)],
        on_turn_start=lambda turn_id, follow_up, pre_roll, voiced: None,
        on_turn_audio=lambda turn_id, chunk: None,
        on_turn_end_local=lambda turn_id, send: events.append(("end", send)),
        on_event=events.append,
        silence_hangover_seconds=0.24,  # 3 quiet chunks end it
    )
    listener.process_chunk(_chunk(0))      # wake word
    listener.process_chunk(_chunk(1000))   # 0.08 s of speech, below the 0.5 s minimum
    for _ in range(3):
        listener.process_chunk(_chunk(0))

    assert ("end", False) in events and ("end", True) not in events
    events.remove(("end", False))
    assert events[0].startswith("wake word heard")
    dropped = events[-1]
    assert dropped.startswith("recording dropped: too little speech")
    assert "speech 0.08s" in dropped and "peak rms 1000" in dropped


def test_sent_recording_is_reported():
    events = []
    listener = WakeWordListener(
        wake_models=[FakeWakeModel(trigger_on_call=1)],
        **TurnRecorder().callbacks(),
        on_event=events.append,
        silence_hangover_seconds=0.24,
    )
    listener.process_chunk(_chunk(0))
    for _ in range(8):                     # 0.64 s of speech
        listener.process_chunk(_chunk(1000))
    for _ in range(3):
        listener.process_chunk(_chunk(0))

    assert events[-1].startswith("recording sent:")
    assert "speech 0.64s" in events[-1]


def _talk(listener, seconds, amplitude=1000):
    for _ in range(round(seconds / 0.08)):
        listener.process_chunk(_chunk(amplitude))


def test_default_limits_allow_long_speech_up_to_45_seconds():
    turns = TurnRecorder()
    listener = WakeWordListener(wake_models=[FakeWakeModel(trigger_on_call=1)], **turns.callbacks())
    listener.process_chunk(_chunk(0))  # wake word
    _talk(listener, 30)
    assert turns.sent == [] and listener.state == "recording"
    _talk(listener, 16)
    assert len(turns.sent) == 1


def test_default_limits_keep_recording_through_a_3_8_second_pause():
    # The backend ends a streamed turn after 2.0 s of silence; the tray's own
    # end is only a fallback for when the backend's verdict never comes.
    turns = TurnRecorder()
    listener = WakeWordListener(wake_models=[FakeWakeModel(trigger_on_call=1)], **turns.callbacks())
    listener.process_chunk(_chunk(0))
    _talk(listener, 1)
    _talk(listener, 3.84, amplitude=0)
    assert turns.sent == [] and listener.state == "recording"
    _talk(listener, 0.16, amplitude=0)  # 4.0 s of quiet ends it
    assert len(turns.sent) == 1


# --- streaming a turn and the backend's verdict ------------------------------


def test_local_fallback_default_is_four_seconds():
    import wake_listener

    assert wake_listener.LOCAL_FALLBACK_SILENCE_SECONDS == 4.0


def test_recording_streams_pre_roll_then_chunks():
    turns = TurnRecorder()
    chunk_seconds = CHUNK_SAMPLES / SAMPLE_RATE
    listener = WakeWordListener(
        wake_models=[FakeWakeModel(trigger_on_call=2)],
        **turns.callbacks(),
        pre_roll_seconds=chunk_seconds * 2,
    )
    before, trigger = _chunk(111), _chunk(222)
    listener.process_chunk(before)
    listener.process_chunk(trigger)        # wake word
    spoken = [_chunk(1000 + i) for i in range(3)]
    for chunk in spoken:
        listener.process_chunk(chunk)

    assert turns.starts == [(1, False, before + trigger, 0.0)]
    assert turns.chunks == [(1, chunk) for chunk in spoken]
    assert turns.ends == []
    assert listener.state == "recording"


def test_follow_up_turn_start_carries_onset_as_voiced():
    listener, _, turns, _ = _conversation_listener()
    onset = [_chunk(1000 + i) for i in range(4)]
    for chunk in onset:
        listener.process_chunk(chunk)

    turn_id, follow_up, pre_roll, voiced = turns.starts[-1]
    assert turn_id == 2 and follow_up is True
    assert abs(voiced - 0.32) < 1e-9
    assert pre_roll.endswith(b"".join(onset))


def _recording_listener(**kwargs):
    turns, events = TurnRecorder(), []
    listener = WakeWordListener(
        wake_models=[FakeWakeModel(trigger_on_call=1)],
        **turns.callbacks(),
        on_event=events.append,
        clock=FakeClock(),
        **kwargs,
    )
    listener.process_chunk(_chunk(0))      # wake word: turn 1
    return listener, turns, events


def test_backend_turn_end_sends_the_recording():
    listener, turns, events = _recording_listener()
    _talk(listener, 0.8)
    _talk(listener, 2.0, amplitude=0)      # the backend's end of turn, before the fallback

    listener.turn_ended(1, False)

    assert listener.state == "sending"
    assert turns.ends == []
    assert events[-1].startswith("recording sent:")
    _talk(listener, 5.0, amplitude=0)      # no local end afterwards either
    assert turns.ends == []


def test_backend_drop_returns_to_conversation():
    listener, _, turns, events = _conversation_listener()
    _talk(listener, 0.8)                   # a follow-up the backend finds no words in
    assert listener.state == "recording"

    listener.turn_ended(2, True)

    assert listener.state == "conversation"
    assert turns.sent and len(turns.sent) == 1  # only the first turn ended locally
    assert events[-1].startswith("recording dropped")


def test_backend_drop_of_a_wake_word_turn_returns_to_listening():
    listener, turns, _ = _recording_listener()
    _talk(listener, 0.8)
    listener.turn_ended(1, True)
    assert listener.state == "listening"
    assert turns.ends == []


def test_two_seconds_of_silence_no_longer_ends_locally():
    listener, turns, _ = _recording_listener()
    _talk(listener, 0.8)
    _talk(listener, 2.4, amplitude=0)
    assert listener.state == "recording"
    assert turns.ends == []


def test_local_fallback_after_four_seconds():
    listener, turns, _ = _recording_listener()
    _talk(listener, 0.8)
    _talk(listener, 3.92, amplitude=0)
    assert turns.ends == []
    listener.process_chunk(_chunk(0))      # 4.0 s of quiet
    assert turns.ends == [(1, True)]
    assert listener.state == "sending"
    listener.turn_ended(1, False)          # the backend's verdict arrives late: nothing changes
    assert listener.state == "sending"


def test_local_fallback_drops_too_little_speech():
    listener, turns, _ = _recording_listener()
    _talk(listener, 0.16)
    _talk(listener, 4.0, amplitude=0)
    assert turns.ends == [(1, False)]
    assert listener.state == "listening"


def test_turn_ended_for_another_turn_is_ignored():
    listener, turns, _ = _recording_listener()
    _talk(listener, 0.8)
    listener.turn_ended(2, False)
    listener.turn_ended(0, True)
    assert listener.state == "recording"
    _talk(listener, 0.16)
    assert turns.chunks[-1][0] == 1


def test_turn_ended_outside_recording_is_ignored():
    listener, _, turns, _ = _conversation_listener()
    listener.turn_ended(1, True)           # turn 1 already ended locally
    assert listener.state == "conversation"


def test_each_recording_gets_the_next_turn_id():
    listener, _, turns, _ = _conversation_listener()
    _talk(listener, 0.8)
    listener.turn_ended(2, False)
    listener.mark_sending_finished()
    _talk(listener, 0.8)
    assert [start[0] for start in turns.starts] == [1, 2, 3]


# --- conversation mode -------------------------------------------------------


class FakeClock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now


def _conversation_listener(**kwargs):
    """A listener that has just finished answering one wake-word turn."""
    clock = FakeClock()
    turns, events = TurnRecorder(), []
    listener = WakeWordListener(
        wake_models=[FakeWakeModel(trigger_on_call=1)],
        **turns.callbacks(),
        on_event=events.append,
        silence_hangover_seconds=0.24,
        clock=clock,
        **kwargs,
    )
    listener.process_chunk(_chunk(0))  # wake word
    _talk(listener, 0.64)
    _talk(listener, 0.24, amplitude=0)
    assert turns.sent and turns.sent[-1][1] is False
    listener.mark_sending_finished()
    return listener, clock, turns, events


def test_answer_finishing_enters_conversation_mode():
    listener, _, _, events = _conversation_listener()
    assert listener.state == "conversation"
    assert "conversation mode on (120s)" in events


def test_sustained_speech_starts_follow_up_recording():
    listener, _, turns, events = _conversation_listener()
    onset = [_chunk(1000 + i) for i in range(4)]  # 0.32 s, distinguishable chunks
    for chunk in onset:
        listener.process_chunk(chunk)
    assert listener.state == "recording"
    assert "follow-up speech started (no wake word)" in events
    _talk(listener, 0.4)
    _talk(listener, 0.24, amplitude=0)
    audio, follow_up = turns.sent[-1]
    assert follow_up is True
    assert all(chunk in audio for chunk in onset)


def test_short_burst_does_not_start_recording():
    listener, _, _, _ = _conversation_listener()
    _talk(listener, 0.24)               # 3 loud chunks
    listener.process_chunk(_chunk(0))   # quiet resets the onset count
    _talk(listener, 0.24)
    assert listener.state == "conversation"


def test_window_expiry_returns_to_wake_word_mode():
    listener, clock, _, events = _conversation_listener()
    clock.now += 121
    listener.process_chunk(_chunk(0))
    assert listener.state == "listening"
    assert "conversation mode off (timed out)" in events
    _talk(listener, 1.0)                # speech without the wake word is ignored now
    assert listener.state == "listening"


def test_each_answer_restarts_the_window():
    listener, clock, turns, _ = _conversation_listener()
    clock.now += 100
    _talk(listener, 0.8)
    _talk(listener, 0.24, amplitude=0)
    listener.mark_sending_finished()
    clock.now += 100                    # 200 s after the first answer, 100 s after the second
    listener.process_chunk(_chunk(0))
    assert listener.state == "conversation"


def test_wake_word_in_conversation_starts_normal_recording():
    clock = FakeClock()
    turns = TurnRecorder()
    listener = WakeWordListener(
        wake_models=[FakeWakeModel(trigger_on_call=2)],
        **turns.callbacks(),
        silence_hangover_seconds=0.24,
        clock=clock,
    )
    listener.mark_sending_finished()    # straight into conversation mode
    listener.process_chunk(_chunk(0))   # model call 1: nothing
    listener.process_chunk(_chunk(0))   # model call 2: wake word
    assert listener.state == "recording"
    _talk(listener, 0.64)
    _talk(listener, 0.24, amplitude=0)
    assert [follow_up for _, follow_up in turns.sent] == [False]


def test_dropped_follow_up_returns_to_conversation():
    listener, _, turns, events = _conversation_listener()
    count = len(turns.sent)
    _talk(listener, 0.32)               # onset only: 0.32 s of speech, under the 0.5 s minimum
    _talk(listener, 0.24, amplitude=0)
    assert len(turns.sent) == count
    assert listener.state == "conversation"


def test_end_conversation_only_acts_in_conversation():
    listener, _, _, events = _conversation_listener()
    _talk(listener, 0.32)
    assert listener.state == "recording"
    listener.end_conversation()
    assert listener.state == "recording"
    _talk(listener, 0.4)
    _talk(listener, 0.24, amplitude=0)
    listener.mark_sending_finished()
    listener.end_conversation()
    assert listener.state == "listening"
    assert events[-1] == "conversation mode off (ended)"


def test_blank_follow_up_keeps_the_original_window():
    listener, clock, _, _ = _conversation_listener()
    clock.now += 100
    _talk(listener, 0.8)                # a follow-up the server finds no words in
    _talk(listener, 0.24, amplitude=0)
    listener.mark_sending_finished(answered=False)
    assert listener.state == "conversation"
    clock.now += 30                     # 130 s after the answer: the window has run out
    listener.process_chunk(_chunk(0))
    assert listener.state == "listening"


def test_blank_follow_up_after_the_window_ran_out_returns_to_listening():
    listener, clock, _, _ = _conversation_listener()
    clock.now += 100
    _talk(listener, 0.8)
    _talk(listener, 0.24, amplitude=0)
    clock.now += 30                     # the window ends while the follow-up is sent
    listener.mark_sending_finished(answered=False)
    assert listener.state == "listening"


def test_failed_send_returns_to_listening_without_a_window():
    listener, _, turns, events = _conversation_listener()
    _talk(listener, 0.8)                # follow-up
    _talk(listener, 0.24, amplitude=0)
    listener.mark_sending_failed()
    assert listener.state == "listening"
    assert events[-1] == "conversation mode off (no answer)"
    count = len(turns.sent)
    _talk(listener, 1.0)                # speech without the wake word is ignored now
    assert listener.state == "listening" and len(turns.sent) == count


def test_failed_wake_word_turn_stays_listening():
    turns = TurnRecorder()
    listener = WakeWordListener(
        wake_models=[FakeWakeModel(trigger_on_call=1)],
        **turns.callbacks(),
        silence_hangover_seconds=0.24,
        clock=FakeClock(),
    )
    listener.process_chunk(_chunk(0))   # wake word
    _talk(listener, 0.64)
    _talk(listener, 0.24, amplitude=0)
    listener.mark_sending_failed()
    assert listener.state == "listening"


# --- barge-in while she speaks ------------------------------------------------


def _playing_listener(**kwargs):
    """A listener whose turn was sent and whose reply is now playing."""
    clock = FakeClock()
    calls = {"barge_in": 0, "probes": [], "turns": TurnRecorder()}

    def on_barge_in():
        calls["barge_in"] += 1

    listener = WakeWordListener(
        wake_models=[FakeWakeModel(trigger_on_call=1)],
        **calls["turns"].callbacks(),
        on_barge_in=on_barge_in,
        on_probe_ready=calls["probes"].append,
        silence_hangover_seconds=0.24,
        clock=clock,
        **kwargs,
    )
    listener.process_chunk(_chunk(0))  # wake word
    _talk(listener, 2.4)               # long enough for any minimum used below
    _talk(listener, 0.24, amplitude=0)
    assert listener.state == "sending"
    calls["turns"].clear()
    listener.set_playing(True)
    return listener, clock, calls


def test_barge_in_defaults_match_the_measured_values():
    import wake_listener

    assert wake_listener.BARGE_IN_RMS_THRESHOLD == 300
    assert wake_listener.BARGE_IN_ONSET_SECONDS == 0.24
    assert wake_listener.INTERRUPT_PROBE_SECONDS == 1.0


def test_onset_while_playing_triggers_barge_in():
    # A quick "Stop." measured 3 loud chunks (0.24 s) on the echo-cancelled Yeti
    # (2026-12-19); leftover echo never stayed loud for more than 2 in a row.
    listener, _, calls = _playing_listener()
    _talk(listener, 0.16, amplitude=1000)  # 2 chunks: an echo burst, not yet
    assert calls["barge_in"] == 0 and listener.state == "sending"
    listener.process_chunk(_chunk(1000))   # 3rd chunk: 0.24 s
    assert calls["barge_in"] == 1
    assert listener.state == "recording"


def test_no_barge_in_when_not_playing():
    listener, _, calls = _playing_listener()
    listener.set_playing(False)
    _talk(listener, 1.0, amplitude=1000)
    assert calls["barge_in"] == 0
    assert listener.state == "sending"


def test_quiet_chunks_below_barge_in_threshold_ignored():
    listener, _, calls = _playing_listener()
    _talk(listener, 1.0, amplitude=299)    # leftover echo just under the threshold
    assert calls["barge_in"] == 0
    assert listener.state == "sending"


def test_barge_in_recording_includes_the_pre_roll():
    listener, _, calls = _playing_listener()
    onset = [_chunk(1000 + i) for i in range(4)]
    for chunk in onset:
        listener.process_chunk(chunk)
    _talk(listener, 0.8)                   # past the probe length
    assert len(calls["probes"]) == 1
    assert all(chunk in calls["probes"][0] for chunk in onset)


def test_probe_ready_after_probe_seconds_once():
    listener, _, calls = _playing_listener(pre_roll_seconds=0.32, probe_seconds=1.0)
    _talk(listener, 0.32)                  # onset: 4 chunks, all in the pre-roll
    assert calls["probes"] == []
    _talk(listener, 0.56)                  # 0.88 s recorded
    assert calls["probes"] == []
    _talk(listener, 0.16)                  # 1.04 s recorded
    assert len(calls["probes"]) == 1
    assert len(calls["probes"][0]) == 13 * CHUNK_SAMPLES * 2
    _talk(listener, 1.0)
    assert len(calls["probes"]) == 1


def test_cancel_barge_in_returns_to_sending():
    listener, _, calls = _playing_listener()
    _talk(listener, 1.2)
    assert listener.state == "recording"
    assert listener.cancel_barge_in() is True
    assert listener.state == "sending"
    _talk(listener, 0.24, amplitude=0)     # the dropped recording never finishes
    assert calls["turns"].sent == []
    _talk(listener, 0.32)                  # still playing: a new barge-in can start
    assert calls["barge_in"] == 2


def test_confirmed_barge_in_finishes_as_follow_up():
    listener, _, calls = _playing_listener()
    _talk(listener, 1.2)
    listener.confirm_barge_in()
    listener.set_playing(False)
    _talk(listener, 0.4)
    _talk(listener, 0.24, amplitude=0)     # silence hangover ends it
    assert len(calls["turns"].sent) == 1
    assert calls["turns"].sent[0][1] is True
    assert listener.state == "sending"


def test_cancel_after_the_recording_was_already_sent_reports_false():
    listener, _, calls = _playing_listener()
    _talk(listener, 1.2)
    _talk(listener, 0.24, amplitude=0)     # finished before the probe was answered
    assert len(calls["turns"].sent) == 1
    assert listener.cancel_barge_in() is False
    assert listener.state == "sending"
    _talk(listener, 0.4)                   # the new turn is sending: no barge-in now
    assert calls["barge_in"] == 1


def test_unconfirmed_barge_in_with_too_little_speech_goes_back_to_playing():
    listener, _, calls = _playing_listener(min_utterance_seconds=2.0)
    _talk(listener, 1.2)
    _talk(listener, 0.24, amplitude=0)
    assert calls["turns"].sent == []
    assert listener.state == "sending"
    assert listener.cancel_barge_in() is True


def test_confirmed_barge_in_with_too_little_speech_opens_a_conversation():
    listener, _, calls = _playing_listener(min_utterance_seconds=2.0)
    _talk(listener, 1.2)
    listener.confirm_barge_in()
    _talk(listener, 0.24, amplitude=0)
    assert calls["turns"].sent == []
    assert listener.state == "conversation"


def test_confirm_after_a_dropped_barge_in_opens_a_conversation():
    # A late interrupt_confirmed after the short recording was already dropped
    # must not leave the listener deaf in SENDING.
    listener, _, calls = _playing_listener(min_utterance_seconds=2.0)
    _talk(listener, 1.2)
    _talk(listener, 0.24, amplitude=0)     # dropped: too little speech
    assert listener.state == "sending"
    listener.confirm_barge_in()
    assert listener.state == "conversation"
    _talk(listener, 0.32)                  # the user can simply speak again
    assert listener.state == "recording"


def test_confirm_after_a_cancelled_barge_in_opens_a_conversation():
    listener, _, _ = _playing_listener()
    _talk(listener, 1.2)
    listener.cancel_barge_in()             # e.g. the probe timed out
    listener.confirm_barge_in()            # then the backend said words after all
    assert listener.state == "conversation"


def test_confirm_while_the_recording_is_in_flight_stays_sending():
    listener, _, calls = _playing_listener()
    _talk(listener, 1.2)
    _talk(listener, 0.24, amplitude=0)     # went out as the next turn
    listener.confirm_barge_in()
    assert listener.state == "sending"


def test_stale_cancel_leaves_a_newer_barge_in_alone():
    listener, _, calls = _playing_listener()
    _talk(listener, 1.2)                   # barge-in 1
    assert listener.cancel_barge_in(1) is True
    _talk(listener, 0.32)                  # barge-in 2 starts
    assert calls["barge_in"] == 2
    assert listener.cancel_barge_in(1) is True  # an answer meant for barge-in 1
    assert listener.state == "recording"
    assert listener.cancel_barge_in(2) is True
    assert listener.state == "sending"


def test_late_confirm_after_a_false_cancel_keeps_the_sent_turn_sending():
    # The barge-in recording went out as the next turn; then a resume (or the
    # probe timeout) cancels -> False, and the app stops her with a confirm.
    # The user's turn is still queued, so the listener must stay in SENDING.
    listener, _, calls = _playing_listener()
    _talk(listener, 1.2)
    _talk(listener, 0.24, amplitude=0)
    assert len(calls["turns"].sent) == 1
    assert listener.cancel_barge_in(1) is False
    listener.confirm_barge_in()
    assert listener.state == "sending"
    assert listener.cancel_barge_in(1) is False  # still known as sent
    _talk(listener, 0.4)                          # nothing starts while the turn is queued
    assert listener.state == "sending"
    listener.mark_sending_finished()
    assert listener.state == "conversation"


def test_unsettled_barge_in_dropped_by_backend_goes_back_to_sending():
    listener, _, calls = _playing_listener()
    _talk(listener, 1.2)                   # barge-in 2 (turn 2), probe out, not settled
    turn_id = calls["turns"].starts[-1][0]
    assert listener.state == "recording"

    listener.turn_ended(turn_id, True)

    assert listener.state == "sending"
    assert calls["turns"].sent == []
    assert listener.cancel_barge_in() is True  # nothing was sent: she carries on
    _talk(listener, 0.32)                  # still playing: a new barge-in can start
    assert calls["barge_in"] == 2


def test_unsettled_barge_in_kept_by_backend_is_known_as_sent():
    listener, _, calls = _playing_listener()
    _talk(listener, 1.2)
    turn_id = calls["turns"].starts[-1][0]

    listener.turn_ended(turn_id, False)

    assert listener.state == "sending"
    assert calls["turns"].sent == []
    assert listener.cancel_barge_in() is False  # went out as the next turn
    _talk(listener, 0.4)                   # not playing any more: no new barge-in
    assert calls["barge_in"] == 1


def test_cancelled_barge_in_ends_its_turn_without_sending():
    listener, _, calls = _playing_listener()
    _talk(listener, 1.2)
    turn_id = calls["turns"].starts[-1][0]
    listener.cancel_barge_in()
    assert calls["turns"].ends == [(turn_id, False)]


def test_begin_typed_turn_only_when_idle():
    listener, _, _, _ = _conversation_listener()
    assert listener.state == "conversation"
    assert listener.begin_typed_turn() is True
    assert listener.state == "sending"
    assert listener.begin_typed_turn() is False  # already sending
    listener.mark_sending_finished()
    assert listener.state == "conversation"

    listener.end_conversation()
    assert listener.state == "listening"
    assert listener.begin_typed_turn() is True
    assert listener.state == "sending"

    listener.mark_sending_finished()
    _talk(listener, 0.32)  # a follow-up starts recording
    assert listener.state == "recording"
    assert listener.begin_typed_turn() is False
    assert listener.state == "recording"


def test_begin_typed_turn_refused_while_playing():
    listener, _, _ = _playing_listener()
    assert listener.state == "sending"
    listener.mark_sending_finished()
    listener.set_playing(True)
    assert listener.begin_typed_turn() is False
    assert listener.state == "conversation"


def test_muted_listener_ignores_the_mic():
    turns = TurnRecorder()
    model = FakeWakeModel(trigger_on_call=1)
    listener = WakeWordListener(wake_models=[model], **turns.callbacks())
    listener.set_muted(True)

    listener.process_chunk(_chunk(0))

    assert listener.state == "listening"
    assert model.calls == 0 and turns.starts == []
    listener.set_muted(False)
    listener.process_chunk(_chunk(0))
    assert listener.state == "recording"


def test_mute_during_a_turn_drops_it_and_ignores_the_mic():
    turns = TurnRecorder()
    listener = WakeWordListener(
        wake_models=[FakeWakeModel(trigger_on_call=1)], **turns.callbacks(), min_utterance_seconds=0.0
    )
    listener.mark_sending_finished()  # a conversation is open
    listener.process_chunk(_chunk(0))
    assert listener.state == "recording"
    listener.process_chunk(_chunk(1000))

    listener.set_muted(True)

    assert listener.state == "listening"
    assert turns.ends == [(1, False)]  # dropped, nothing sent as a question
    before = len(turns.chunks)
    for _ in range(10):
        listener.process_chunk(_chunk(1000))
    assert len(turns.chunks) == before and listener.state == "listening"
    listener.mark_sending_finished()  # a reply finishing while muted opens no conversation
    assert listener.state == "listening"


def test_mute_ends_an_open_conversation():
    listener = WakeWordListener(wake_models=[FakeWakeModel()], **TurnRecorder().callbacks())
    listener.mark_sending_finished()
    assert listener.state == "conversation"
    listener.set_muted(True)
    assert listener.state == "listening"


def test_echo_of_her_is_not_an_interruption_once_the_persons_loudness_is_known():
    listener, _, calls = _playing_listener()
    listener.room.level = 4000.0
    _talk(listener, 1.0, amplitude=900)     # over 300, but far under how loud they talk
    assert calls["barge_in"] == 0
    _talk(listener, 0.24, amplitude=1100)
    assert calls["barge_in"] == 1 and listener.turn_limit == 1000


def test_in_a_quiet_room_too_she_talks_on_until_the_voice_is_known():
    listener, _, calls = _playing_listener()
    _talk(listener, 0.24, amplitude=1000)
    assert calls["barge_in"] == 1 and not listener.room.noisy and listener.barge_in_waits


def test_soft_words_count_again_once_she_stopped():
    listener, _, calls = _playing_listener()
    listener.room.level = 4000.0
    _talk(listener, 0.24, amplitude=1100)
    assert listener.turn_limit == 1000
    listener.confirm_barge_in()
    assert listener.turn_limit == 300
