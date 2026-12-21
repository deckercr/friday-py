from unittest.mock import MagicMock, patch

import numpy as np

from app.stt import SpeechToText


def _fake_segment(text: str):
    segment = MagicMock()
    segment.text = text
    return segment


@patch("app.stt.WhisperModel")
def test_transcribe_joins_segment_texts(mock_whisper_model_cls):
    mock_model = MagicMock()
    mock_model.transcribe.return_value = (
        [_fake_segment(" hello "), _fake_segment("world ")],
        MagicMock(),
    )
    mock_whisper_model_cls.return_value = mock_model

    stt = SpeechToText(model_size="tiny", device="cpu", compute_type="int8")
    result = stt.transcribe(np.zeros(16000, dtype=np.float32))

    assert result == "hello world"
    mock_whisper_model_cls.assert_called_once_with(
        "tiny", device="cpu", compute_type="int8"
    )


def _scored_segment(text: str, no_speech_prob: float):
    segment = _fake_segment(text)
    segment.no_speech_prob = no_speech_prob
    return segment


@patch("app.stt.WhisperModel")
def test_max_no_speech_prob_drops_noise_heard_as_words(mock_whisper_model_cls):
    # Scores measured on the echo-cancelled Yeti (2026-12-19): words scored
    # 0.00-0.02, coughs and claps 0.27-0.79 ("Cough Cough", "Thanks for watching!").
    mock_model = MagicMock()
    mock_model.transcribe.return_value = (
        [_scored_segment(" Cough Cough", 0.27), _scored_segment(" Wait...", 0.01)],
        MagicMock(),
    )
    mock_whisper_model_cls.return_value = mock_model
    stt = SpeechToText()
    audio = np.zeros(16000, dtype=np.float32)

    assert stt.transcribe(audio, max_no_speech_prob=0.15) == "Wait..."
    assert stt.transcribe(audio) == "Cough Cough Wait..."


@patch("app.stt.WhisperModel")
def test_max_no_speech_prob_leaves_nothing_for_pure_noise(mock_whisper_model_cls):
    mock_model = MagicMock()
    mock_model.transcribe.return_value = ([_scored_segment(" Thank you.", 0.79)], MagicMock())
    mock_whisper_model_cls.return_value = mock_model

    assert SpeechToText().transcribe(np.zeros(16000, dtype=np.float32), max_no_speech_prob=0.15) == ""


@patch("app.stt.WhisperModel")
def test_probe_logs_every_segment_it_heard_with_its_score(mock_whisper_model_cls, caplog):
    mock_whisper_model_cls.return_value.transcribe.return_value = (
        [_scored_segment(" Let me finish.", 0.04), _scored_segment(" Thank you.", 0.55)],
        None,
    )
    with caplog.at_level("INFO", logger="app.stt"):
        text = SpeechToText().transcribe(np.zeros(16000, np.float32), max_no_speech_prob=0.15)
    assert text == "Let me finish."
    assert "probe heard 'Let me finish.' (no-speech 0.04, kept)" in caplog.text
    assert "probe heard 'Thank you.' (no-speech 0.55, dropped)" in caplog.text


@patch("app.stt.WhisperModel")
def test_probe_logs_when_it_heard_nothing(mock_whisper_model_cls, caplog):
    mock_whisper_model_cls.return_value.transcribe.return_value = ([], None)
    with caplog.at_level("INFO", logger="app.stt"):
        SpeechToText().transcribe(np.zeros(16000, np.float32), max_no_speech_prob=0.15)
    assert "probe heard nothing" in caplog.text


@patch("app.stt.WhisperModel")
def test_plain_transcripts_are_not_logged(mock_whisper_model_cls, caplog):
    mock_whisper_model_cls.return_value.transcribe.return_value = (
        [_scored_segment(" Hello.", 0.01)], None,
    )
    with caplog.at_level("INFO", logger="app.stt"):
        SpeechToText().transcribe(np.zeros(16000, np.float32))
    assert "probe heard" not in caplog.text
