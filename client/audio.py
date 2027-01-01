"""
Microphone capture and speaker playback, at the sample format this project
uses everywhere: 16kHz mono int16 PCM.
"""
import collections
import os
import queue
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np
import sounddevice as sd

SAMPLE_RATE = 16000
CHANNELS = 1
CHUNK_SIZE = 1024
# Bounds how much audio can queue up if the consumer (wake-word scoring)
# falls behind - generous enough to absorb a brief stall, capped so a
# sustained one drops old audio and stays real-time instead of growing
# memory and processing increasingly stale chunks. At ~80ms/chunk this is
# roughly 4s of headroom.
QUEUE_MAXSIZE = 50
# No block from the mic helper for this long means it is stuck (e.g. after an
# audio restart); the tray kills and replaces it.
MIC_STALL_SECONDS = 2.0


class MicStalled(Exception):
    """The mic helper delivered no audio for MIC_STALL_SECONDS."""


def _start_mic_helper(chunk_samples: int, sample_rate: int):
    return subprocess.Popen(
        [
            sys.executable,
            "-u",
            str(Path(__file__).with_name("mic_helper.py")),
            "--rate",
            str(sample_rate),
            "--block",
            str(chunk_samples),
        ],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,  # PortAudio prints floods of ALSA warnings
        start_new_session=True,
        # numpy's OpenBLAS would spin up a thread per core for ~0.8 s at each start
        env={**os.environ, "OPENBLAS_NUM_THREADS": "1"},
    )


def _kill_helper(process) -> None:
    try:
        process.kill()
    except Exception:  # noqa: BLE001 - already gone
        pass
    try:
        return process.wait()
    except Exception:  # noqa: BLE001
        return None


def _put_dropping_oldest(chunk_queue: "queue.Queue", item) -> None:
    while True:
        try:
            chunk_queue.put_nowait(item)
            return
        except queue.Full:
            try:
                chunk_queue.get_nowait()
            except queue.Empty:
                pass
            if item is not None:
                print("Warning: audio capture queue full, dropping oldest chunk")


def _read_chunks(stdout, size: int, chunk_queue: "queue.Queue") -> None:
    """Reader thread: whole chunks from the helper's stdout into the bounded
    queue (oldest dropped when full); None marks the end of the stream."""
    try:
        while True:
            buffer = b""
            while len(buffer) < size:
                part = stdout.read(size - len(buffer))
                if not part:
                    _put_dropping_oldest(chunk_queue, None)
                    return
                buffer += part
            _put_dropping_oldest(chunk_queue, buffer)
    except Exception:  # noqa: BLE001 - a killed helper's pipe may raise
        _put_dropping_oldest(chunk_queue, None)


def listen_chunks(
    chunk_samples: int = CHUNK_SIZE,
    sample_rate: int = SAMPLE_RATE,
    channels: int = CHANNELS,
    *,
    stall_seconds: float = MIC_STALL_SECONDS,
    start_helper=_start_mic_helper,
):
    """
    Yields raw int16 mono PCM chunks (chunk_samples samples each) from the
    default input device, forever. The mic is read by a helper child process
    (mic_helper.py); raises MicStalled when no chunk arrives for stall_seconds,
    and always kills and reaps the helper when the generator ends or raises.
    """
    size = chunk_samples * 2 * channels
    process = start_helper(chunk_samples, sample_rate)
    ended = ""
    try:
        chunk_queue: "queue.Queue[bytes | None]" = queue.Queue(maxsize=QUEUE_MAXSIZE)
        threading.Thread(target=_read_chunks, args=(process.stdout, size, chunk_queue), daemon=True).start()
        while True:
            try:
                chunk = chunk_queue.get(timeout=stall_seconds)
            except queue.Empty:
                ended = "stalled"
                raise MicStalled(f"no audio for {stall_seconds:g}s") from None
            if chunk is None:
                ended = "stopped"
                raise RuntimeError("the mic helper stopped")
            yield chunk
    finally:
        try:
            own_exit = process.poll()  # set only when the helper ended by itself
        except Exception:  # noqa: BLE001
            own_exit = None
        exit_code = _kill_helper(process)
        if ended:
            code = own_exit if own_exit is not None else exit_code
            print(f"Mic helper ended: {ended} (exit code {code})")


# A gap in her audio at least this long (while playing) is worth a log line;
# longer than DRY_SPELL_MAX_SECONDS is the silence between two replies.
DRY_SPELL_MIN_SECONDS = 0.15
DRY_SPELL_MAX_SECONDS = 5.0


class _Segment:
    """One sentence's queued audio."""

    def __init__(self, index: int, rate: int):
        self.index = index
        self.rate = rate
        self.data = bytearray()
        self.started = False


def _open_output_stream(rate: int, channels: int, callback):
    return sd.OutputStream(samplerate=rate, channels=channels, dtype="int16", callback=callback)


class Player:
    """Plays a response's speech through one output stream whose callback
    pulls from an internal buffer, so writing never blocks on playback and
    playback can be paused or dropped mid-sentence. Each sentence's audio is
    tagged with its index so a caller can tell how many sentences were heard.
    The stream is reopened only when the next sentence is at a different
    sample rate (the voice server's 32kHz vs Piper's 16kHz fallback), and only
    after the audio queued at the old rate has drained."""

    def __init__(self, channels: int = CHANNELS, *, open_stream=_open_output_stream, stall_timeout: float = 3.0, clock=time.monotonic):
        self._clock = clock
        self._playing = False  # the last callback played audio
        self._dry = None  # (start, sentence index, where) while the output runs dry
        self._dry_records: list = []
        self._channels = channels
        self._open_stream = open_stream
        self._stall_timeout = stall_timeout
        self._error = None
        self._last_progress = time.monotonic()
        self._lock = threading.Lock()
        self._segments: "collections.deque[_Segment]" = collections.deque()
        self._stream = None
        self._rate = None
        self._paused = False
        self._level = 0.0
        self._reopening = False
        self._closed = False
        self._started = 0
        self.silent = False  # her voice is muted: what is queued counts as said, unheard and at once

    # -- producer side (any thread except the audio callback) --

    def _log_dry_spells(self) -> None:
        with self._lock:
            records, self._dry_records = self._dry_records, []
        for ms, index, where in records:
            print(f"audio ran dry {ms} ms {where} (sentence {index})", flush=True)

    def start_sentence(self, index: int, sample_rate: int) -> None:
        self._log_dry_spells()
        with self._lock:
            self._segments.append(_Segment(index, sample_rate))
            self._pass_over()
            need_open = self._stream is None and not self._reopening and not self.silent
        if need_open:
            self._reopen(sample_rate)

    def write(self, pcm: bytes) -> None:
        self._log_dry_spells()
        with self._lock:
            if not self._segments:
                self._segments.append(_Segment(0, self._rate or SAMPLE_RATE))
            self._segments[-1].data += pcm
            self._pass_over()
            need_open = self._stream is None and not self._reopening and not self.silent
            rate = self._segments[0].rate
        if need_open:
            self._reopen(rate)

    def _pass_over(self) -> None:
        """While her voice is muted: what is queued counts as said. No output
        device is needed for that. Called under the lock."""
        if not self.silent or self._paused:
            return
        for seg in self._segments:
            if seg.data and not seg.started:
                seg.started = True
                self._started += 1
            seg.data.clear()
        while len(self._segments) > 1:
            self._segments.popleft()
        self._playing = False

    def pause(self) -> None:
        with self._lock:
            self._paused = True

    def resume(self) -> None:
        with self._lock:
            self._paused = False
            self._pass_over()

    def drop(self) -> int:
        """Discard everything queued; returns how many sentences had started
        playing since the last drop."""
        with self._lock:
            self._segments.clear()
            self._dry = None
            self._playing = False
            started, self._started = self._started, 0
            return started

    def sentences_started(self) -> int:
        with self._lock:
            return self._started

    def wait_done(self, timeout: "float | None") -> bool:
        """True once everything queued has played; False if the timeout ran
        out. Time spent paused does not count against the timeout. Raises
        RuntimeError if the output device failed to open or stopped pulling
        audio, so a broken device can't hang the caller."""
        step = 0.005
        waited = 0.0
        last = time.monotonic()
        while True:
            now = time.monotonic()
            with self._lock:
                if not any(seg.data for seg in self._segments):
                    return True
                paused = self._paused
                if self._error is not None:
                    raise RuntimeError(f"audio output failed: {self._error}") from self._error
                if not paused and not self._reopening:
                    if self._stream is None:
                        raise RuntimeError("audio output stream is not open")
                    if now - self._last_progress > self._stall_timeout:
                        raise RuntimeError("audio output stalled: device stopped playing")
            if not paused:
                waited += now - last
            last = now
            if timeout is not None and waited >= timeout:
                return False
            time.sleep(step)

    def close(self) -> None:
        """Release the device. Call wait_done first to let queued audio finish."""
        self._log_dry_spells()
        with self._lock:
            self._closed = True
            self._dry = None
            self._playing = False
            self._level = 0.0
            stream, self._stream, self._rate = self._stream, None, None
        if stream is not None:
            stream.stop()
            stream.close()

    @property
    def level(self) -> float:
        """RMS of the last block written to the speakers, 0.0-1.0 of full scale."""
        return self._level

    # -- stream management --

    def _reopen(self, rate: int) -> None:
        with self._lock:
            if self._reopening or self._closed:
                return
            self._reopening = True
            old, self._stream = self._stream, None
        try:
            if old is not None:
                old.stop()
                old.close()
            stream = self._open_stream(rate, self._channels, self._callback)
            stream.start()
        except Exception as exc:
            with self._lock:
                self._error = exc
                self._reopening = False
            raise
        # One step: a callback of the new stream must never see it neither
        # reopening nor installed, or it would start a second stream.
        with self._lock:
            self._reopening = False
            if not self._closed:
                self._stream, self._rate = stream, rate
                self._last_progress = time.monotonic()
                return
        stream.stop()  # close() ran while we were opening
        stream.close()

    def _reopen_in_background(self, rate: int) -> None:
        try:
            self._reopen(rate)
        except Exception:  # noqa: BLE001 - recorded in self._error; wait_done raises it
            pass

    # -- audio thread --

    def _track_dry(self, got: int, want: int) -> None:
        """Called under the lock, never logs: notes when the output runs out of
        audio mid-reply and, once it resumes, queues (ms, sentence, where)."""
        now = self._clock()
        if self._paused or not self._segments:
            self._dry = None
            self._playing = False
            return
        if got and self._dry is not None:
            start, index, where = self._dry
            self._dry = None
            seconds = now - start
            if DRY_SPELL_MIN_SECONDS <= seconds <= DRY_SPELL_MAX_SECONDS:
                self._dry_records.append((round(seconds * 1000), index, where))
        if got < want:
            if self._dry is None and (got or self._playing):
                seg = self._segments[0]
                self._dry = (now, seg.index, "mid-sentence" if seg.started else "between sentences")
        else:
            self._dry = None
        self._playing = got > 0

    def _callback(self, outdata, frames, time_info, status) -> None:
        width = 2 * self._channels
        want = frames * width
        out = bytearray()
        reopen_rate = None
        with self._lock:
            if self.silent and not self._paused:
                self._pass_over()
            elif not self._paused:
                while len(out) < want and self._segments:
                    seg = self._segments[0]
                    if not seg.data and len(self._segments) > 1:
                        self._segments.popleft()
                        continue
                    if seg.rate != self._rate:
                        # Old-rate audio has fully drained; swap streams off
                        # this thread.
                        if not self._reopening:
                            reopen_rate = seg.rate
                        break
                    if not seg.data:
                        break
                    take = seg.data[: want - len(out)]
                    del seg.data[: len(take)]
                    out += take
                    if not seg.started:
                        seg.started = True
                        self._started += 1
            self._track_dry(len(out), want)
        out += bytes(want - len(out))
        self._last_progress = time.monotonic()
        block = np.frombuffer(bytes(out), dtype="int16")
        self._level = float(np.sqrt(np.mean(block.astype(np.float32) ** 2)) / 32768) if len(block) else 0.0
        outdata[:] = block.reshape(frames, self._channels)
        if reopen_rate is not None:
            threading.Thread(target=self._reopen_in_background, args=(reopen_rate,), daemon=True).start()
