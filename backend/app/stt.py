import logging
import re
import time

import numpy as np
from faster_whisper import WhisperModel

logger = logging.getLogger(__name__)
# How Whisper writes a name it doesn't know.
_QWEN_CODE = re.compile(r"\b(?:qu?w?[ei]nn?s?|kw[ei]n|gw[ei]n+|queen|quinn|qu[ao]n)[\s-]?(code|coder)\b", re.IGNORECASE)


def hear_names(text: str) -> str:
    """The names this assistant knows, spelled right."""
    return _QWEN_CODE.sub("Qwen Code", text)


RETRY_TEMPERATURES = [0.0, 0.4]  # Whisper's own list has six, each a full try
TOKENS_PER_SECOND = 10           # fast speech is about 5
SLOW_SECONDS = 4.0
_ONLY_THE_HINT = re.compile(r"^\W*(?:qwen\W*(?:code\W*)*)+$", re.IGNORECASE)


class SpeechToText:
    def __init__(
        self,
        model_size: str = "small.en",
        device: str = "cpu",
        compute_type: str = "int8",
    ):
        self._model = WhisperModel(model_size, device=device, compute_type=compute_type)

    def transcribe(self, audio: np.ndarray, max_no_speech_prob: float | None = None) -> str:
        """Transcribe audio. With max_no_speech_prob, drop every segment Whisper
        rates at or above that chance of holding no speech: it writes words even
        for a cough or a clap ("Thank you.", "Thanks for watching!")."""
        started = time.monotonic()
        # A name Whisper doesn't know. Not for a barge-in probe: a hint must
        # never help a cough become words.
        hint = "Qwen Code" if max_no_speech_prob is None else None
        segments = self._segments(audio, hint)
        if hint and _ONLY_THE_HINT.match(" ".join(s.text for s in segments)):
            segments = self._segments(audio, None)  # with the hint, plain noise becomes the name
        took = time.monotonic() - started
        if took > SLOW_SECONDS:
            logger.warning("transcribing %.1f s of audio took %.1f s (temperatures %s, %d characters)",
                           len(audio) / 16000, took, [round(s.temperature, 1) for s in segments],
                           sum(len(s.text) for s in segments))
        if max_no_speech_prob is not None:
            # Only barge-in probes pass a limit; log what each one heard so a
            # real interruption read as noise can be told from a cough.
            for s in segments:
                logger.info(
                    "probe heard %r (no-speech %.2f, %s)", s.text.strip(), s.no_speech_prob,
                    "kept" if s.no_speech_prob < max_no_speech_prob else "dropped",
                )
            if not segments:
                logger.info("probe heard nothing")
            segments = [s for s in segments if s.no_speech_prob < max_no_speech_prob]
        return hear_names(" ".join(segment.text.strip() for segment in segments))

    def _segments(self, audio: np.ndarray, hint: str | None) -> list:
        # vad_filter strips silence/non-speech before transcribing, instead
        # of feeding the whole buffer (including any trailing silence from
        # how long a push-to-talk press was held) straight to the model.
        # condition_on_previous_text=False stops Whisper's known repetition-
        # loop failure mode, where it re-uses prior output as context and
        # spirals into repeating itself on longer or noisier clips. The limits
        # on length and retries keep a loop within one clip short as well.
        segments, _ = self._model.transcribe(
            audio, vad_filter=True, condition_on_previous_text=False, hotwords=hint,
            temperature=RETRY_TEMPERATURES,
            max_new_tokens=min(200, 30 + round(TOKENS_PER_SECOND * len(audio) / 16000)),
        )
        return list(segments)
