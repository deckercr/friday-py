import logging

from app.voice import FallbackVoice
from app.voice_client import VoiceInterrupted, VoiceUnavailable


class Piper:
    def __init__(self):
        self.calls = []

    def speak(self, text, speed=0.9):
        self.calls.append((text, speed))
        yield (16000, b"pp")


class Down:
    def speak(self, text, speed=0.9):
        raise VoiceUnavailable("refused")
        yield  # pragma: no cover


class DiesMidSentence:
    def speak(self, text, speed=0.9):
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


class Sovits:
    def __init__(self):
        self.calls = []

    def speak(self, text, speed=0.9):
        self.calls.append((text, speed))
        yield (32000, b"vv")


class FakeSettings:
    def __init__(self, voice, speed):
        self._v = {"voice": voice, "speed": speed}

    def get(self):
        return dict(self._v)


def test_piper_choice_skips_the_voice_server():
    sovits, piper = Sovits(), Piper()
    out = list(FallbackVoice(sovits, piper, FakeSettings("piper", 1.2)).speak("Hi."))
    assert out == [(16000, b"pp")]
    assert sovits.calls == []
    assert piper.calls == [("Hi.", 1.2)]


def test_sovits_passes_speed_to_the_voice_server():
    sovits, piper = Sovits(), Piper()
    out = list(FallbackVoice(sovits, piper, FakeSettings("sovits", 1.1)).speak("Hi."))
    assert out == [(32000, b"vv")]
    assert sovits.calls == [("Hi.", 1.1)]
    assert piper.calls == []


def test_sovits_falls_back_to_piper_at_the_chosen_speed():
    piper = Piper()
    out = list(FallbackVoice(Down(), piper, FakeSettings("sovits", 0.7)).speak("Hi."))
    assert out == [(16000, b"pp")]
    assert piper.calls == [("Hi.", 0.7)]


def test_no_settings_means_sovits_at_default_speed():
    sovits = Sovits()
    list(FallbackVoice(sovits, Piper()).speak("Hi."))
    assert sovits.calls == [("Hi.", 0.9)]
