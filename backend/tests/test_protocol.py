import json

from app.protocol import (
    EndUtteranceMessage,
    ErrorMessage,
    FilesMessage,
    ResponseCompleteMessage,
    ResponseTextMessage,
    TextTurnMessage,
    TranscriptMessage,
    VoiceIdMessage,
    decode,
    encode,
)


def test_encode_transcript_message():
    result = encode(TranscriptMessage(text="hello"))
    assert json.loads(result) == {"text": "hello", "type": "transcript"}


def test_encode_response_text_message():
    result = encode(ResponseTextMessage(text="hi there"))
    assert json.loads(result) == {"text": "hi there", "sample_rate": 16000, "type": "response_text"}


def test_encode_error_message():
    result = encode(ErrorMessage(message="boom"))
    assert json.loads(result) == {"message": "boom", "type": "error"}


def test_encode_end_utterance_message():
    result = encode(EndUtteranceMessage())
    assert json.loads(result) == {"type": "end_utterance"}


def test_encode_response_complete_message():
    result = encode(ResponseCompleteMessage())
    assert json.loads(result) == {"type": "response_complete", "written": "", "tools": []}


def test_encode_response_complete_message_with_tools():
    result = encode(ResponseCompleteMessage(written="x", tools=["checked the weather"]))
    assert json.loads(result) == {
        "type": "response_complete", "written": "x", "tools": ["checked the weather"],
    }


def test_encode_response_complete_message_with_written_reply():
    result = encode(ResponseCompleteMessage(written="x"))
    assert json.loads(result) == {"type": "response_complete", "written": "x", "tools": []}


def test_decode_round_trip():
    raw = encode(TranscriptMessage(text="round trip"))
    assert decode(raw) == {"text": "round trip", "type": "transcript"}


def test_text_turn_message_round_trip():
    raw = encode(TextTurnMessage(text="What day is Christmas?"))
    assert decode(raw) == {"type": "text_turn", "text": "What day is Christmas?", "files": []}


def test_files_message_round_trip():
    assert decode(encode(FilesMessage(ids=["a", "b"]))) == {"type": "files", "ids": ["a", "b"]}


def test_encode_voice_id_message():
    result = encode(VoiceIdMessage(
        turn_id=3, reason="scored", name="you", score=0.8, second_name=None, second_score=None,
        mic="mic-a",
    ))
    assert json.loads(result) == {
        "type": "voice_id", "turn_id": 3, "reason": "scored", "name": "you", "score": 0.8,
        "second_name": None, "second_score": None, "mic": "mic-a",
    }
