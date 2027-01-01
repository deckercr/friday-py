import logging
import re

import numpy as np
from faster_whisper import WhisperModel

logger = logging.getLogger(__name__)
# How Whisper writes a name it doesn't know.
_QWEN_CODE = re.compile(r"\b(?:qu?w?[ei]nn?s?|kw[ei]n|gw[ei]n+|queen|quinn|qu[ao]n)[\s-]?(code|coder)\b", re.IGNORECASE)


def hear_names(text: str) -> str:
    """The names this assistant knows, spelled right."""
    return _QWEN_CODE.sub("Qwen Code", text)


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
        # vad_filter strips silence/non-speech before transcribing, instead
        # of feeding the whole buffer (including any trailing silence from
        # how long a push-to-talk press was held) straight to the model.
        # condition_on_previous_text=False stops Whisper's known repetition-
        # loop failure mode, where it re-uses prior output as context and
        # spirals into repeating itself on longer or noisier clips.
        segments, _ = self._model.transcribe(
            audio, vad_filter=True, condition_on_previous_text=False,
            # A name Whisper doesn't know. Not for a barge-in probe: a hint must
            # never help a cough become words.
            hotwords="Qwen Code" if max_no_speech_prob is None else None,
        )
        if max_no_speech_prob is not None:
            # Only barge-in probes pass a limit; log what each one heard so a
            # real interruption read as noise can be told from a cough.
            segments = list(segments)
            for s in segments:
                logger.info(
                    "probe heard %r (no-speech %.2f, %s)", s.text.strip(), s.no_speech_prob,
                    "kept" if s.no_speech_prob < max_no_speech_prob else "dropped",
                )
            if not segments:
                logger.info("probe heard nothing")
            segments = [s for s in segments if s.no_speech_prob < max_no_speech_prob]
        return hear_names(" ".join(segment.text.strip() for segment in segments))
