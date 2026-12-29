"""
Wake-word listening state machine:
LISTENING -> RECORDING -> SENDING -> CONVERSATION -> (RECORDING | LISTENING).

After each answer the listener stays in CONVERSATION for a window, where
sustained speech starts a recording without the wake word; when the window
runs out it goes back to LISTENING, which needs the wake word again.

While SENDING and her reply is playing (set_playing(True)), sustained speech
above a higher threshold is a barge-in: on_barge_in() fires and a follow-up
recording starts. Once it holds probe_seconds of audio, on_probe_ready()
gets that audio so the backend can say whether it held words. The caller
then either cancel_barge_in() (no words: back to SENDING, she carries on) or
confirm_barge_in() (she stopped: the recording ends like any follow-up).

Each recording is streamed as it is recorded: on_turn_start(turn_id,
follow_up, pre_roll, pre_roll_voiced_seconds) when it starts, then
on_turn_audio(turn_id, chunk) per chunk. The backend decides where the turn
ends and turn_ended(turn_id, dropped) brings its verdict; the listener's own
end (LOCAL_FALLBACK_SILENCE_SECONDS of quiet, or the length cap) is a
fallback that calls on_turn_end_local(turn_id, send) - send=True asks the
backend to end the turn now, send=False drops it.

Pure logic, no audio hardware or network access - process_chunk() is fed
raw int16 mono PCM chunks by the caller (a real microphone stream in
production, synthetic chunks in tests). wake_models are objects exposing
score(chunk: bytes) -> float; a chunk triggers recording if any model's
score meets wake_threshold. See wake_word_model.py for the real
openWakeWord-backed implementation of that interface.
"""
import collections
import threading
import time

import numpy as np

from room import BASE_LIMIT, Room

LISTENING = "listening"
RECORDING = "recording"
SENDING = "sending"
CONVERSATION = "conversation"

SAMPLE_RATE = 16000
CHUNK_SAMPLES = 1280  # ~80ms at 16kHz - openWakeWord's expected chunk size

WAKE_THRESHOLD = 0.5
SILENCE_RMS_THRESHOLD = 300
# Speech over her reply, measured on the echo-cancelled mic (deploy/laptop/README.md):
# leftover echo stays under ~120 except brief bursts while the canceller re-locks.
BARGE_IN_RMS_THRESHOLD = 300
BARGE_IN_ONSET_SECONDS = 0.24  # 3 chunks: a quick "Stop." (0.24 s); echo bursts never ran past 2
INTERRUPT_PROBE_SECONDS = 1.0  # recorded audio sent to the backend to check for words
# The backend ends a streamed turn (after 2.0 s of quiet: 1.0 cut off the
# pause after the wake word, 1.5 still cut mid-thought pauses, 2026-12-15 log).
# The tray's own end only covers a backend verdict that never comes.
LOCAL_FALLBACK_SILENCE_SECONDS = 4.0
MAX_UTTERANCE_SECONDS = 45.0  # 20 cut off longer turns (2026-12-15 log); backend accepts up to 60
MIN_UTTERANCE_SECONDS = 0.5
PRE_ROLL_SECONDS = 0.5
CONVERSATION_WINDOW_SECONDS = 120.0  # restarted each time an answer finishes
# With other sound in the room the limit is higher and the backend checks whose
# voice it is, so the 2-3 loud chunks of a "yes" or "stop" are enough.
NOISY_ONSET_SECONDS = 0.16
FOLLOW_UP_ONSET_SECONDS = 0.32  # sustained speech that starts a follow-up (4 chunks), not a single spike


class WakeWordListener:
    def __init__(
        self,
        wake_models,
        on_turn_start,
        on_turn_audio,
        on_turn_end_local,
        on_state_change=None,
        on_event=None,
        on_barge_in=None,
        on_probe_ready=None,
        wake_threshold: float = WAKE_THRESHOLD,
        silence_rms_threshold: float = SILENCE_RMS_THRESHOLD,
        silence_hangover_seconds: float = LOCAL_FALLBACK_SILENCE_SECONDS,
        max_utterance_seconds: float = MAX_UTTERANCE_SECONDS,
        min_utterance_seconds: float = MIN_UTTERANCE_SECONDS,
        pre_roll_seconds: float = PRE_ROLL_SECONDS,
        conversation_window_seconds: float = CONVERSATION_WINDOW_SECONDS,
        follow_up_onset_seconds: float = FOLLOW_UP_ONSET_SECONDS,
        barge_in_rms_threshold: float = BARGE_IN_RMS_THRESHOLD,
        barge_in_onset_seconds: float = BARGE_IN_ONSET_SECONDS,
        probe_seconds: float = INTERRUPT_PROBE_SECONDS,
        on_called=None,
        clock=time.monotonic,
        sample_rate: int = SAMPLE_RATE,
        chunk_samples: int = CHUNK_SAMPLES,
    ):
        self._wake_models = wake_models
        self._on_turn_start = on_turn_start
        self._on_turn_audio = on_turn_audio
        self._on_turn_end_local = on_turn_end_local
        self._on_state_change = on_state_change or (lambda state: None)
        # Human-readable diagnostics (wake word heard, recording sent or
        # dropped and why) - the only trace of a turn that never reaches
        # the server.
        self._on_event = on_event or (lambda message: None)
        self._wake_threshold = wake_threshold
        self._silence_rms_threshold = silence_rms_threshold
        self._silence_hangover_seconds = silence_hangover_seconds
        self._max_utterance_seconds = max_utterance_seconds
        self._min_utterance_seconds = min_utterance_seconds
        self._chunk_seconds = chunk_samples / sample_rate
        self._conversation_window_seconds = conversation_window_seconds
        self._follow_up_onset_seconds = follow_up_onset_seconds
        self._on_barge_in = on_barge_in or (lambda: None)
        self._on_probe_ready = on_probe_ready or (lambda audio: None)
        self._barge_in_rms_threshold = barge_in_rms_threshold
        self._barge_in_onset_seconds = barge_in_onset_seconds
        self._probe_seconds = probe_seconds
        self._clock = clock
        self._on_called = on_called or (lambda turn_id: None)
        self.room = Room()
        self.turn_limit = silence_rms_threshold  # this recording's; fixed when it starts
        self.barge_in_called = False
        # She talks on until the backend knows the voice; only her name pauses her.
        self.barge_in_waits = False
        self._loudness = []  # this recording's chunks
        self._fresh = False
        # Chunks arrive on the mic thread; mark_sending_finished and
        # end_conversation come from the send thread and the tray menu.
        self._lock = threading.RLock()
        self._conversation_deadline = None  # set while a conversation window is open
        self._onset_seconds = 0.0
        self._playing = False       # her reply is audible: speech may be a barge-in
        self._draining = False      # what is left of it still plays, but can't be stopped
        self._barge_in = False      # recording a barge-in that is not yet settled
        self._barge_in_sent = False  # that recording finished and went out before it was settled
        self._probe_sent = False
        self._barge_in_count = 0    # barge-in N is the Nth on_barge_in() call
        self._follow_up = False
        self._turn_id = 0           # the current (or last) recording's turn; counts up from 1
        self._muted = False         # the mic is ignored entirely

        pre_roll_len = max(1, round(pre_roll_seconds / self._chunk_seconds))
        self._pre_roll = collections.deque(maxlen=pre_roll_len)

        self._state = LISTENING
        self._utterance_chunks = []
        self._silence_seconds = 0.0
        self._recording_seconds = 0.0
        self._voiced_seconds = 0.0
        self._peak_rms = 0.0

    @property
    def state(self) -> str:
        return self._state

    def set_playing(self, playing: bool) -> None:
        """Her reply started (True) or stopped (False) being audible. Only
        while it plays can speech during SENDING become a barge-in."""
        with self._lock:
            self._playing = playing
            if playing:
                # The name that started this turn is still in the models' memory;
                # heard again it would stop the reply it asked for.
                self._reset_wake_models()
            self._onset_seconds = 0.0
            self._pre_roll.clear()

    def set_draining(self, draining: bool) -> None:
        """The last of her reply plays on after its turn failed: until it ends,
        what the mic hears says nothing about the room."""
        with self._lock:
            self._draining = draining

    @property
    def muted(self) -> bool:
        return self._muted

    def set_muted(self, muted: bool) -> None:
        """While muted every mic chunk is ignored: no wake word, no turn, no
        barge-in. Muting during a recording drops that turn (nothing is sent
        as a question) and ends conversation mode; a reply already playing
        finishes."""
        with self._lock:
            if muted == self._muted:
                return
            self._muted = muted
            self._onset_seconds = 0.0
            self._pre_roll.clear()
            self._reset_wake_models()
            if not muted:
                return
            self._conversation_deadline = None
            if self._state == RECORDING:
                if self._barge_in:
                    self.cancel_barge_in()  # back to SENDING, she carries on
                else:
                    self._end_recording(send=False, source="local")
            elif self._state == CONVERSATION:
                self._on_event("conversation mode off (muted)")
                self._set_state(LISTENING)

    def cancel_barge_in(self, barge_in_id: "int | None" = None) -> bool:
        """The barge-in was not speech: drop its recording and go back to
        SENDING with her reply playing. Returns False only when the recording
        had already finished and gone out as the next turn (then nothing is
        dropped, and the caller should treat the barge-in as confirmed).
        With barge_in_id (N for the Nth on_barge_in call), a newer barge-in
        is left alone: it has its own probe coming."""
        with self._lock:
            if barge_in_id is not None and barge_in_id != self._barge_in_count:
                return True
            if self._barge_in and self._state == RECORDING:
                self._barge_in = False
                self._utterance_chunks = []
                self._onset_seconds = 0.0
                self._pre_roll.clear()
                self._playing = True
                self._on_event("barge-in cancelled (no words); she carries on")
                self._set_state(SENDING)
                self._on_turn_end_local(self._turn_id, False)
                return True
            if self._barge_in_sent:
                # Kept until that turn is finished (mark_sending_*), so a
                # later confirm still knows a turn is queued.
                return False
            self._barge_in = False
            return True

    def confirm_barge_in(self) -> None:
        """She stopped for the barge-in: its recording continues as an
        ordinary follow-up in a fresh conversation window (she did answer)."""
        with self._lock:
            self._playing = False
            if self._barge_in:
                self._barge_in = False
                self.turn_limit = self._limit(self._silence_rms_threshold)
                self._conversation_deadline = self._clock() + self._conversation_window_seconds
                self._on_event("barge-in confirmed; recording continues as a follow-up")
            elif self._barge_in_sent:
                pass  # the user's words are queued as the next turn: stay SENDING
            elif self._state == SENDING:
                # The confirm came after the recording was dropped (or after
                # a timeout cancelled it): nothing is in flight, so listen for
                # the user again instead of waiting for a turn that never ends.
                self._reset_wake_models()
                self._conversation_deadline = self._clock() + self._conversation_window_seconds
                self._on_event("barge-in confirmed late; conversation mode on")
                self._set_state(CONVERSATION)

    def mark_sending_finished(self, answered: bool = True) -> None:
        """The turn is done. An answer opens (or restarts) the conversation
        window; a turn with no answer (a blank follow-up) keeps the window it
        had, so background noise cannot hold conversation mode open."""
        with self._lock:
            self._clear_barge_in()
            self._reset_wake_models()
            self._onset_seconds = 0.0
            if not answered:
                self._resume_window_or_listen()
                return
            if self._muted:
                self._conversation_deadline = None
                self._set_state(LISTENING)
                return
            self._conversation_deadline = self._clock() + self._conversation_window_seconds
            self._on_event(f"conversation mode on ({self._conversation_window_seconds:.0f}s)")
            self._set_state(CONVERSATION)

    def mark_sending_failed(self) -> None:
        """No answer came (server unreachable or errored): back to needing the wake word."""
        with self._lock:
            self._clear_barge_in()
            self._reset_wake_models()
            self._onset_seconds = 0.0
            if self._conversation_deadline is not None:
                self._conversation_deadline = None
                self._on_event("conversation mode off (no answer)")
            self._set_state(LISTENING)

    def begin_typed_turn(self) -> bool:
        """A typed message is about to be sent: take the SENDING state so the
        mic starts no turn meanwhile. Only when idle (listening or in a
        conversation) with nothing playing; otherwise nothing changes."""
        with self._lock:
            if self._state not in (LISTENING, CONVERSATION) or self._playing:
                return False
            self._set_state(SENDING)
            return True

    def end_conversation(self) -> None:
        """Back to needing the wake word; only acts while waiting in a conversation."""
        with self._lock:
            if self._state != CONVERSATION:
                return
            self._conversation_deadline = None
            self._on_event("conversation mode off (ended)")
            self._set_state(LISTENING)

    def turn_ended(self, turn_id: int, dropped: bool) -> None:
        """The backend ended turn `turn_id`: dropped (too little speech, no
        words) or kept as the user's turn. Acts only while that turn is
        still recording; anything else is a verdict that came too late."""
        with self._lock:
            if self._state != RECORDING or turn_id != self._turn_id:
                return
            self._end_recording(send=not dropped, source="backend")

    def process_chunk(self, chunk: bytes) -> None:
        with self._lock:
            if self._muted:
                return
            if self._state == SENDING:
                if self._playing:
                    self._check_barge_in_onset(chunk)
                elif not self._draining:  # her own voice is not the room
                    self.room.hear(_rms(chunk))
                return
            if self._state == CONVERSATION and self._clock() >= self._conversation_deadline:
                self._conversation_deadline = None
                self._on_event("conversation mode off (timed out)")
                self._set_state(LISTENING)
            if self._state in (LISTENING, CONVERSATION):
                self._pre_roll.append(chunk)
                self.room.hear(_rms(chunk))
                best = self._name_score(chunk)
                if best >= self._wake_threshold:
                    self._on_event(f"wake word heard (score {best:.2f})")
                    self._start_recording(follow_up=False)
                elif self._state == CONVERSATION:
                    self._check_follow_up_onset(chunk)
                return
            self._append_and_check_silence(chunk)

    def _name_score(self, chunk: bytes) -> float:
        return max([model.score(chunk) for model in self._wake_models], default=0.0)

    def _limit(self, base: float) -> float:
        """The room's limit, never below the configured one."""
        return max(base, self.room.limit)

    def _onset(self, quiet_seconds: float) -> float:
        noisy = self.room.limit > BASE_LIMIT
        return (min(quiet_seconds, NOISY_ONSET_SECONDS) if noisy else quiet_seconds) - 1e-9

    def _check_follow_up_onset(self, chunk: bytes) -> None:
        if _rms(chunk) >= self._limit(self._silence_rms_threshold):
            self._onset_seconds += self._chunk_seconds
        else:
            self._onset_seconds = 0.0
        # Small tolerance: chunk durations are floats (0.08 * 4 != 0.32 exactly).
        if self._onset_seconds >= self._onset(self._follow_up_onset_seconds):
            self._on_event("follow-up speech started (no wake word)")
            self._start_recording(follow_up=True)

    def _check_barge_in_onset(self, chunk: bytes) -> None:
        self._pre_roll.append(chunk)
        rms, limit = _rms(chunk), max(self._barge_in_rms_threshold, self.room.over_her)
        if rms >= limit:
            self._onset_seconds += self._chunk_seconds
        else:
            self._onset_seconds = 0.0
        self.barge_in_called = self._name_score(chunk) >= self._wake_threshold
        if self.barge_in_called or self._onset_seconds >= self._onset(self._barge_in_onset_seconds):
            self._on_event(("barge-in: her name over her reply" if self.barge_in_called
                            else "barge-in: speech over her reply") + f" (loudness {rms:.0f}, limit {limit:.0f})")
            self._barge_in = True
            self._barge_in_sent = False
            self._probe_sent = False
            self._barge_in_count += 1
            self.barge_in_waits = not self.barge_in_called
            self._on_barge_in()
            self._start_recording(follow_up=True, called=self.barge_in_called)
            if self.barge_in_called:
                self._name_in_follow_up()

    def _name_in_follow_up(self) -> None:
        """Maybe somebody new: the turn is told, and the loudness starts over."""
        self._follow_up = False
        self._fresh = True
        self.barge_in_called = True
        self._on_called(self._turn_id)

    def _clear_barge_in(self) -> None:
        self._playing = False
        self._barge_in = False
        self._barge_in_sent = False

    def _maybe_send_probe(self) -> None:
        if (
            self._barge_in
            and not self._probe_sent
            and self._recording_seconds >= self._probe_seconds - 1e-9
        ):
            self._probe_sent = True
            self._on_probe_ready(b"".join(self._utterance_chunks))

    def _start_recording(self, follow_up: bool, called: bool = False) -> None:
        self._turn_id += 1
        self._utterance_chunks = list(self._pre_roll)
        self._pre_roll.clear()
        self._recording_seconds = len(self._utterance_chunks) * self._chunk_seconds
        self._silence_seconds = 0.0
        # Pre-roll (which includes the wake-word trigger chunk itself, since
        # it was appended to the pre-roll buffer before the trigger check
        # ran) is typically near-silent room tone plus the wake word, not
        # follow-up speech - treated as unvoiced for a simple default.
        # Voiced time is counted only from chunks seen from here on, via
        # _append_and_check_silence.
        self._voiced_seconds = 0.0
        self._peak_rms = 0.0
        self._loudness = []
        self._follow_up = follow_up
        self._fresh = not follow_up
        if called or not follow_up:
            # Whoever said her name, and how loud: the room's limit goes by it.
            self.room.called([_rms(c) for c in self._utterance_chunks])
        self.turn_limit = max(self._limit(self._silence_rms_threshold), self.room.over_her if self._barge_in else 0.0)
        if follow_up:
            # The onset chunks (already in the pre-roll) were speech.
            self._voiced_seconds = self._onset_seconds
        self._onset_seconds = 0.0
        self._set_state(RECORDING)
        self._on_turn_start(
            self._turn_id, follow_up, b"".join(self._utterance_chunks), self._voiced_seconds
        )
        self._maybe_send_probe()
        if self._recording_seconds >= self._max_utterance_seconds:
            self._finish_utterance()

    def _append_and_check_silence(self, chunk: bytes) -> None:
        # Kept as well as streamed: a barge-in's probe is the recording so far.
        self._utterance_chunks.append(chunk)
        self._recording_seconds += self._chunk_seconds
        self._on_turn_audio(self._turn_id, chunk)

        rms = _rms(chunk)
        self._loudness.append(rms)
        self._peak_rms = max(self._peak_rms, rms)
        if self._follow_up and self._name_score(chunk) >= self._wake_threshold:
            self._on_event("her name heard in the follow-up")
            self._name_in_follow_up()
        if rms < self.turn_limit:
            self._silence_seconds += self._chunk_seconds
        else:
            self._silence_seconds = 0.0
            self._voiced_seconds += self._chunk_seconds

        self._maybe_send_probe()
        if (
            self._silence_seconds >= self._silence_hangover_seconds
            or self._recording_seconds >= self._max_utterance_seconds
        ):
            self._finish_utterance()

    def _finish_utterance(self) -> None:
        """The listener's own end: the local fallback or the length cap."""
        self._end_recording(send=self._voiced_seconds >= self._min_utterance_seconds, source="local")

    def _end_recording(self, send: bool, source: str) -> None:
        """End the recording as sent or dropped. `source` "local" is the
        listener's own end and tells the caller through on_turn_end_local;
        "backend" is the backend's verdict, which needs no message back."""
        turn_id = self._turn_id
        self._utterance_chunks = []
        measurements = (
            f"speech {self._voiced_seconds:.2f}s of {self._recording_seconds:.2f}s recorded, "
            f"peak rms {self._peak_rms:.0f} (speech threshold {self.turn_limit:.0f})"
        )
        if not send:
            reason = "too little speech" if source == "local" else "by the backend"
            self._on_event(f"recording dropped: {reason} - {measurements}")
            self._reset_wake_models()
            if self._barge_in:
                # Not settled yet: her reply is still paused or playing.
                self._barge_in = False
                self._onset_seconds = 0.0
                self._pre_roll.clear()
                self._set_state(SENDING)
            else:
                self._resume_window_or_listen()
            if source == "local":
                self._on_turn_end_local(turn_id, False)
            return
        self._on_event(f"recording sent: {measurements}")
        self.room.talked(self._loudness, self.turn_limit, fresh=self._fresh)
        if self._barge_in:
            # Went out before the probe was answered; the caller stops her
            # when it learns this from cancel_barge_in().
            self._barge_in = False
            self._barge_in_sent = True
            self._playing = False
        self._set_state(SENDING)
        if source != "local":
            return
        try:
            self._on_turn_end_local(turn_id, True)
        except Exception:
            # The listener already entered SENDING above (before the mic
            # thread could know whether this callback would succeed) - if
            # it raises, restore LISTENING here rather than staying stuck
            # discarding every subsequent chunk. No answer happened, so no
            # conversation window opens.
            self._reset_wake_models()
            self._conversation_deadline = None
            self._set_state(LISTENING)
            raise

    def _resume_window_or_listen(self) -> None:
        if self._conversation_deadline is not None and self._clock() < self._conversation_deadline:
            self._set_state(CONVERSATION)
        else:
            self._conversation_deadline = None
            self._set_state(LISTENING)

    def _reset_wake_models(self) -> None:
        for model in self._wake_models:
            if hasattr(model, "reset"):
                model.reset()

    def _set_state(self, new_state: str) -> None:
        self._state = new_state
        self._on_state_change(new_state)


def _rms(chunk: bytes) -> float:
    samples = np.frombuffer(chunk, dtype=np.int16)
    return float(np.sqrt(np.mean(samples.astype(np.float64) ** 2))) if samples.size else 0.0
