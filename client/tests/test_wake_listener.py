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


def test_ignores_chunks_below_wake_threshold():
    listener = WakeWordListener(
        wake_models=[FakeWakeModel()], on_utterance_ready=lambda audio, follow_up: None
    )

    listener.process_chunk(_chunk(0))

    assert listener.state == "listening"


def test_wake_word_trigger_starts_recording():
    listener = WakeWordListener(
        wake_models=[FakeWakeModel(trigger_on_call=1)],
        on_utterance_ready=lambda audio, follow_up: None,
    )

    listener.process_chunk(_chunk(0))

    assert listener.state == "recording"


def test_pre_roll_is_prepended_when_recording_starts():
    delivered = []
    chunk_seconds = CHUNK_SAMPLES / SAMPLE_RATE
    listener = WakeWordListener(
        wake_models=[FakeWakeModel(trigger_on_call=2)],
        on_utterance_ready=lambda audio, follow_up: delivered.append(audio),
        pre_roll_seconds=chunk_seconds * 2,   # keep the 2 most recent chunks
        max_utterance_seconds=chunk_seconds,  # end immediately once recording starts
        min_utterance_seconds=0.0,
    )
    pre_roll_chunk = _chunk(111)
    trigger_chunk = _chunk(222)

    listener.process_chunk(pre_roll_chunk)  # listening: buffered into pre-roll
    listener.process_chunk(trigger_chunk)   # triggers -> recording -> already at max duration -> sends

    assert delivered[0] == pre_roll_chunk + trigger_chunk


def test_silence_hangover_ends_utterance_and_delivers_audio():
    delivered = []
    chunk_seconds = CHUNK_SAMPLES / SAMPLE_RATE
    listener = WakeWordListener(
        wake_models=[FakeWakeModel(trigger_on_call=1)],
        on_utterance_ready=lambda audio, follow_up: delivered.append(audio),
        silence_rms_threshold=100,
        silence_hangover_seconds=chunk_seconds * 2,
        min_utterance_seconds=0.0,
    )

    listener.process_chunk(_chunk(0))     # triggers wake word -> recording
    listener.process_chunk(_chunk(5000))  # loud speech chunk
    listener.process_chunk(_chunk(0))     # silence chunk 1
    listener.process_chunk(_chunk(0))     # silence chunk 2 -> hangover reached

    assert listener.state == "sending"
    assert len(delivered) == 1


def test_loud_chunk_resets_silence_timer():
    delivered = []
    chunk_seconds = CHUNK_SAMPLES / SAMPLE_RATE
    listener = WakeWordListener(
        wake_models=[FakeWakeModel(trigger_on_call=1)],
        on_utterance_ready=lambda audio, follow_up: delivered.append(audio),
        silence_rms_threshold=100,
        silence_hangover_seconds=chunk_seconds * 2,
    )

    listener.process_chunk(_chunk(0))     # trigger -> recording
    listener.process_chunk(_chunk(0))     # silence chunk 1
    listener.process_chunk(_chunk(5000))  # loud -> resets silence timer
    listener.process_chunk(_chunk(0))     # silence chunk 1 (again, not 2 in a row)

    assert listener.state == "recording"
    assert delivered == []


def test_max_duration_forces_end_even_without_silence():
    delivered = []
    chunk_seconds = CHUNK_SAMPLES / SAMPLE_RATE
    listener = WakeWordListener(
        wake_models=[FakeWakeModel(trigger_on_call=1)],
        on_utterance_ready=lambda audio, follow_up: delivered.append(audio),
        max_utterance_seconds=chunk_seconds * 2,
        min_utterance_seconds=0.0,
    )

    listener.process_chunk(_chunk(0))     # trigger -> recording
    listener.process_chunk(_chunk(5000))  # loud, non-silent, but hits max duration

    assert listener.state == "sending"
    assert len(delivered) == 1


def test_short_utterance_below_min_duration_is_dropped_silently():
    delivered = []
    chunk_seconds = CHUNK_SAMPLES / SAMPLE_RATE
    listener = WakeWordListener(
        wake_models=[FakeWakeModel(trigger_on_call=1)],
        on_utterance_ready=lambda audio, follow_up: delivered.append(audio),
        max_utterance_seconds=chunk_seconds,  # ends after just 1 chunk
        min_utterance_seconds=1.0,            # far longer than what gets recorded
    )

    listener.process_chunk(_chunk(0))  # trigger -> recording -> immediately hits max duration

    assert listener.state == "listening"
    assert delivered == []


def test_sending_state_ignores_further_scoring_until_marked_finished():
    chunk_seconds = CHUNK_SAMPLES / SAMPLE_RATE
    model = FakeWakeModel(trigger_on_call=1)
    listener = WakeWordListener(
        wake_models=[model],
        on_utterance_ready=lambda audio, follow_up: None,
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
        on_utterance_ready=lambda audio, follow_up: None,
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
    delivered = []
    chunk_seconds = CHUNK_SAMPLES / SAMPLE_RATE
    model = FakeWakeModel(trigger_on_call=1)
    listener = WakeWordListener(
        wake_models=[model],
        on_utterance_ready=lambda audio, follow_up: delivered.append(audio),
        max_utterance_seconds=chunk_seconds,  # ends after just 1 chunk
        min_utterance_seconds=1.0,            # far longer than what gets recorded
    )

    listener.process_chunk(_chunk(0))  # trigger -> recording -> immediately hits max duration -> dropped

    assert listener.state == "listening"
    assert delivered == []
    assert model.reset_calls == 1


def test_bare_wake_word_with_no_follow_up_speech_is_dropped_at_realistic_defaults():
    """Regression test for the min-duration guard being dead code at the
    shipped defaults: a loud wake-word trigger chunk followed immediately by
    enough silence to end the utterance (no real follow-up speech) must
    still be dropped, because only *voiced* time counts toward the minimum
    duration - not total buffered time (pre-roll + silence hangover alone
    exceeds min_utterance_seconds at the shipped defaults).
    """
    delivered = []
    listener = WakeWordListener(
        wake_models=[FakeWakeModel(trigger_on_call=1)],
        on_utterance_ready=lambda audio, follow_up: delivered.append(audio),
        # pre_roll_seconds, silence_hangover_seconds, min_utterance_seconds
        # intentionally left at their real-world defaults.
    )

    listener.process_chunk(_chunk(5000))  # loud trigger chunk ("Friday" itself)
    assert listener.state == "recording"

    # Enough consecutive silent chunks to reach the default hangover.
    import math

    from wake_listener import SILENCE_HANGOVER_SECONDS

    for _ in range(math.ceil(SILENCE_HANGOVER_SECONDS / 0.08) + 1):
        listener.process_chunk(_chunk(0))

    assert listener.state == "listening"
    assert delivered == []


def test_on_state_change_fires_for_each_transition():
    chunk_seconds = CHUNK_SAMPLES / SAMPLE_RATE
    seen = []
    listener = WakeWordListener(
        wake_models=[FakeWakeModel(trigger_on_call=1)],
        on_utterance_ready=lambda audio, follow_up: None,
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

    def _raising_callback(audio_bytes, follow_up):
        raise RuntimeError("boom")

    listener = WakeWordListener(
        wake_models=[model],
        on_utterance_ready=_raising_callback,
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
        on_utterance_ready=lambda audio, follow_up: events.append("sent"),
        on_event=events.append,
        silence_hangover_seconds=0.24,  # 3 quiet chunks end it
    )
    listener.process_chunk(_chunk(0))      # wake word
    listener.process_chunk(_chunk(1000))   # 0.08 s of speech, below the 0.5 s minimum
    for _ in range(3):
        listener.process_chunk(_chunk(0))

    assert "sent" not in events
    assert events[0].startswith("wake word heard")
    dropped = events[-1]
    assert dropped.startswith("recording dropped: too little speech")
    assert "speech 0.08s" in dropped and "peak rms 1000" in dropped


def test_sent_recording_is_reported():
    events = []
    listener = WakeWordListener(
        wake_models=[FakeWakeModel(trigger_on_call=1)],
        on_utterance_ready=lambda audio, follow_up: None,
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
    sent = []
    listener = WakeWordListener(wake_models=[FakeWakeModel(trigger_on_call=1)], on_utterance_ready=lambda audio, follow_up: sent.append(audio))
    listener.process_chunk(_chunk(0))  # wake word
    _talk(listener, 30)
    assert sent == [] and listener.state == "recording"
    _talk(listener, 16)
    assert len(sent) == 1


def test_default_limits_keep_recording_through_a_1_8_second_pause():
    sent = []
    listener = WakeWordListener(wake_models=[FakeWakeModel(trigger_on_call=1)], on_utterance_ready=lambda audio, follow_up: sent.append(audio))
    listener.process_chunk(_chunk(0))
    _talk(listener, 1)
    _talk(listener, 1.8, amplitude=0)  # thinking pause
    assert sent == [] and listener.state == "recording"
    _talk(listener, 0.3, amplitude=0)  # 2.1 s of quiet ends it
    assert len(sent) == 1


# --- conversation mode -------------------------------------------------------


class FakeClock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now


def _conversation_listener(**kwargs):
    """A listener that has just finished answering one wake-word turn."""
    clock = FakeClock()
    delivered, events = [], []
    listener = WakeWordListener(
        wake_models=[FakeWakeModel(trigger_on_call=1)],
        on_utterance_ready=lambda audio, follow_up: delivered.append((audio, follow_up)),
        on_event=events.append,
        silence_hangover_seconds=0.24,
        clock=clock,
        **kwargs,
    )
    listener.process_chunk(_chunk(0))  # wake word
    _talk(listener, 0.64)
    _talk(listener, 0.24, amplitude=0)
    assert delivered and delivered[-1][1] is False
    listener.mark_sending_finished()
    return listener, clock, delivered, events


def test_answer_finishing_enters_conversation_mode():
    listener, _, _, events = _conversation_listener()
    assert listener.state == "conversation"
    assert "conversation mode on (120s)" in events


def test_sustained_speech_starts_follow_up_recording():
    listener, _, delivered, events = _conversation_listener()
    onset = [_chunk(1000 + i) for i in range(4)]  # 0.32 s, distinguishable chunks
    for chunk in onset:
        listener.process_chunk(chunk)
    assert listener.state == "recording"
    assert "follow-up speech started (no wake word)" in events
    _talk(listener, 0.4)
    _talk(listener, 0.24, amplitude=0)
    audio, follow_up = delivered[-1]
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
    listener, clock, delivered, _ = _conversation_listener()
    clock.now += 100
    _talk(listener, 0.8)
    _talk(listener, 0.24, amplitude=0)
    listener.mark_sending_finished()
    clock.now += 100                    # 200 s after the first answer, 100 s after the second
    listener.process_chunk(_chunk(0))
    assert listener.state == "conversation"


def test_wake_word_in_conversation_starts_normal_recording():
    clock = FakeClock()
    delivered = []
    listener = WakeWordListener(
        wake_models=[FakeWakeModel(trigger_on_call=2)],
        on_utterance_ready=lambda audio, follow_up: delivered.append(follow_up),
        silence_hangover_seconds=0.24,
        clock=clock,
    )
    listener.mark_sending_finished()    # straight into conversation mode
    listener.process_chunk(_chunk(0))   # model call 1: nothing
    listener.process_chunk(_chunk(0))   # model call 2: wake word
    assert listener.state == "recording"
    _talk(listener, 0.64)
    _talk(listener, 0.24, amplitude=0)
    assert delivered == [False]


def test_dropped_follow_up_returns_to_conversation():
    listener, _, delivered, events = _conversation_listener()
    count = len(delivered)
    _talk(listener, 0.32)               # onset only: 0.32 s of speech, under the 0.5 s minimum
    _talk(listener, 0.24, amplitude=0)
    assert len(delivered) == count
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
    listener, _, delivered, events = _conversation_listener()
    _talk(listener, 0.8)                # follow-up
    _talk(listener, 0.24, amplitude=0)
    listener.mark_sending_failed()
    assert listener.state == "listening"
    assert events[-1] == "conversation mode off (no answer)"
    count = len(delivered)
    _talk(listener, 1.0)                # speech without the wake word is ignored now
    assert listener.state == "listening" and len(delivered) == count


def test_failed_wake_word_turn_stays_listening():
    delivered = []
    listener = WakeWordListener(
        wake_models=[FakeWakeModel(trigger_on_call=1)],
        on_utterance_ready=lambda audio, follow_up: delivered.append(follow_up),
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
    calls = {"barge_in": 0, "probes": [], "delivered": []}

    def on_barge_in():
        calls["barge_in"] += 1

    listener = WakeWordListener(
        wake_models=[FakeWakeModel(trigger_on_call=1)],
        on_utterance_ready=lambda audio, follow_up: calls["delivered"].append((audio, follow_up)),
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
    calls["delivered"].clear()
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
    assert calls["delivered"] == []
    _talk(listener, 0.32)                  # still playing: a new barge-in can start
    assert calls["barge_in"] == 2


def test_confirmed_barge_in_finishes_as_follow_up():
    listener, _, calls = _playing_listener()
    _talk(listener, 1.2)
    listener.confirm_barge_in()
    listener.set_playing(False)
    _talk(listener, 0.4)
    _talk(listener, 0.24, amplitude=0)     # silence hangover ends it
    assert len(calls["delivered"]) == 1
    assert calls["delivered"][0][1] is True
    assert listener.state == "sending"


def test_cancel_after_the_recording_was_already_sent_reports_false():
    listener, _, calls = _playing_listener()
    _talk(listener, 1.2)
    _talk(listener, 0.24, amplitude=0)     # finished before the probe was answered
    assert len(calls["delivered"]) == 1
    assert listener.cancel_barge_in() is False
    assert listener.state == "sending"
    _talk(listener, 0.4)                   # the new turn is sending: no barge-in now
    assert calls["barge_in"] == 1


def test_unconfirmed_barge_in_with_too_little_speech_goes_back_to_playing():
    listener, _, calls = _playing_listener(min_utterance_seconds=2.0)
    _talk(listener, 1.2)
    _talk(listener, 0.24, amplitude=0)
    assert calls["delivered"] == []
    assert listener.state == "sending"
    assert listener.cancel_barge_in() is True


def test_confirmed_barge_in_with_too_little_speech_opens_a_conversation():
    listener, _, calls = _playing_listener(min_utterance_seconds=2.0)
    _talk(listener, 1.2)
    listener.confirm_barge_in()
    _talk(listener, 0.24, amplitude=0)
    assert calls["delivered"] == []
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
    assert len(calls["delivered"]) == 1
    assert listener.cancel_barge_in(1) is False
    listener.confirm_barge_in()
    assert listener.state == "sending"
    assert listener.cancel_barge_in(1) is False  # still known as sent
    _talk(listener, 0.4)                          # nothing starts while the turn is queued
    assert listener.state == "sending"
    listener.mark_sending_finished()
    assert listener.state == "conversation"
