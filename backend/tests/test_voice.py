import logging

from app.voice import FallbackVoice
from app.voice_client import VoiceInterrupted, VoiceUnavailable


class Piper:
    def speak(self, text):
        yield (16000, b"pp")


class Down:
    def speak(self, text):
        raise VoiceUnavailable("refused")
        yield  # pragma: no cover


class DiesMidSentence:
    def speak(self, text):
        yield (32000, b"vv")
        raise VoiceInterrupted("gone")


def test_fallback_on_unavailable(caplog):
    with caplog.at_level(logging.WARNING):
        assert list(FallbackVoice(Down(), Piper()).speak("Hi.")) == [(16000, b"pp")]
    assert "Piper" in caplog.text


def test_no_fallback_after_audio_started(caplog):
    with caplog.at_level(logging.WARNING):
        assert list(FallbackVoice(DiesMidSentence(), Piper()).speak("Hi.")) == [(32000, b"vv")]
    assert "interrupted" in caplog.text
