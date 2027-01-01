import httpx
import pytest

from app.voice_client import VoiceInterrupted, VoiceServerTTS, VoiceUnavailable


def _tts(handler):
    tts = VoiceServerTTS("http://voice")
    tts._client = httpx.Client(base_url="http://voice", transport=httpx.MockTransport(handler))
    return tts


class Pieces(httpx.SyncByteStream):
    def __init__(self, pieces, then_raise=None):
        self._pieces, self._then_raise = pieces, then_raise

    def __iter__(self):
        yield from self._pieces
        if self._then_raise:
            raise self._then_raise


def _ok(pieces, then_raise=None):
    def handler(request):
        return httpx.Response(200, headers={"X-Sample-Rate": "32000"}, stream=Pieces(pieces, then_raise))
    return handler


def test_speak_yields_rate_and_pcm():
    got = list(_tts(_ok([b"\x01\x00\x02\x00"])).speak("Hi."))
    assert {rate for rate, _ in got} == {32000}
    assert b"".join(pcm for _, pcm in got) == b"\x01\x00\x02\x00"


def test_speak_realigns_odd_reads():
    got = list(_tts(_ok([b"\x01", b"\x00\x02", b"\x00"])).speak("Hi."))
    assert all(len(pcm) % 2 == 0 and pcm for _, pcm in got)
    assert b"".join(pcm for _, pcm in got) == b"\x01\x00\x02\x00"


def test_connect_error_is_unavailable():
    def handler(request):
        raise httpx.ConnectError("refused", request=request)
    with pytest.raises(VoiceUnavailable):
        list(_tts(handler).speak("Hi."))


def test_http_500_is_unavailable():
    with pytest.raises(VoiceUnavailable):
        list(_tts(lambda request: httpx.Response(500)).speak("Hi."))


def test_error_after_audio_is_interrupted():
    got = []
    with pytest.raises(VoiceInterrupted):
        for piece in _tts(_ok([b"\x01\x00"], then_raise=httpx.ReadError("gone"))).speak("Hi."):
            got.append(piece)
    assert got == [(32000, b"\x01\x00")]


def test_voice_client_sends_speed():
    import json
    seen = []

    def handler(request):
        seen.append(json.loads(request.content))
        return httpx.Response(200, headers={"X-Sample-Rate": "32000"}, content=b"\x01\x00")

    list(_tts(handler).speak("Hi.", speed=1.2))
    list(_tts(handler).speak("Hi."))
    assert seen == [{"text": "Hi.", "speed": 1.2}, {"text": "Hi.", "speed": 0.9}]
