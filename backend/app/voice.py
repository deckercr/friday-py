"""Friday's voice: the GPT-SoVITS voice server, with Piper when it's unavailable."""
import logging
from collections.abc import Iterator

from app.voice_client import VoiceInterrupted, VoiceUnavailable

logger = logging.getLogger(__name__)


class FallbackVoice:
    def __init__(self, primary, fallback):
        self._primary = primary
        self._fallback = fallback

    def speak(self, text: str) -> Iterator[tuple[int, bytes]]:
        started = False
        try:
            for piece in self._primary.speak(text):
                started = True
                yield piece
        except VoiceUnavailable as exc:
            if started:  # pragma: no cover - VoiceServerTTS raises Interrupted then
                return
            logger.warning("Voice server unavailable (%s); speaking with Piper", exc)
            yield from self._fallback.speak(text)
        except VoiceInterrupted as exc:
            # The listener already heard part of this sentence; repeating it in
            # another voice would be worse than cutting it short.
            logger.warning("Voice server interrupted mid-sentence (%s); dropping the rest", exc)
