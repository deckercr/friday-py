import io
import wave

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.heat import heat_router


class Tts:
    def __init__(self, pieces=((32000, b"\x01\x00"), (32000, b"\x02\x00"))):
        self.said, self.pieces = [], pieces

    def speak(self, text):
        self.said.append(text)
        yield from self.pieces


def _client(tts):
    app = FastAPI()
    app.include_router(heat_router(tts))
    return TestClient(app)


def test_the_warning_is_the_fixed_sentence_in_her_voice():
    tts = Tts()
    answer = _client(tts).post("/api/heat-warning", json={"temp_c": 88})
    assert tts.said == ["My graphics card is at 88 degrees and has been hot for a while. You may want to check on me."]
    assert answer.headers["content-type"] == "audio/wav"
    with wave.open(io.BytesIO(answer.content)) as sound:
        assert (sound.getframerate(), sound.getnchannels(), sound.getsampwidth()) == (32000, 1, 2)
        assert sound.readframes(9) == b"\x01\x00\x02\x00"


def test_the_all_clear_is_a_fixed_sentence_too():
    tts = Tts()
    assert _client(tts).post("/api/heat-warning", json={"temp_c": 72, "cooled": True}).status_code == 200
    assert tts.said == ["My graphics card has cooled down to 72 degrees. All is well again."]


@pytest.mark.parametrize("body", [{"temp_c": 72, "cooled": "yes"}, {}, {"temp_c": "say this"}, {"temp_c": 121}, {"temp_c": -1}, {"temp_c": 88.5},
                                  {"temp_c": True}, {"temp_c": 88, "text": "hello"}])
def test_nothing_else_can_be_said(body):
    tts = Tts()
    assert _client(tts).post("/api/heat-warning", json=body).status_code == 422
    assert tts.said == []


def test_no_sound_is_an_error():
    assert _client(Tts(pieces=())).post("/api/heat-warning", json={"temp_c": 88}).status_code == 503
