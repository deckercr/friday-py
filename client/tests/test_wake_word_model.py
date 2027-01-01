import os
from unittest.mock import MagicMock, patch

import numpy as np

from wake_word_model import OpenWakeWordModel


@patch("wake_word_model.Model")
def test_score_delegates_to_openwakeword_prediction(mock_model_cls):
    mock_model = MagicMock()
    mock_model.predict.return_value = {"hey_friday": 0.87}
    mock_model_cls.return_value = mock_model

    adapter = OpenWakeWordModel(model_path="models/hey_friday.onnx", model_name="hey_friday")
    chunk = np.zeros(1280, dtype=np.int16).tobytes()

    score = adapter.score(chunk)

    assert score == 0.87
    mock_model_cls.assert_called_once()
    _, kwargs = mock_model_cls.call_args
    assert kwargs["wakeword_models"] == ["models/hey_friday.onnx"]
    assert kwargs["inference_framework"] == "onnx"
    # Explicit local paths - never left to openwakeword's own network/write
    # access fallback (see the wake_word_model.py module docstring).
    assert kwargs["melspec_model_path"].endswith(os.path.join("models", "melspectrogram.onnx"))
    assert kwargs["embedding_model_path"].endswith(os.path.join("models", "embedding_model.onnx"))
    assert os.path.exists(kwargs["melspec_model_path"])
    assert os.path.exists(kwargs["embedding_model_path"])
    mock_model.predict.assert_called_once()
    called_samples = mock_model.predict.call_args[0][0]
    assert isinstance(called_samples, np.ndarray)
    assert called_samples.dtype == np.int16


def test_the_name_that_started_a_turn_does_not_stop_her_reply():
    """With the real model, which goes on hearing a name for a moment after it."""
    import wave

    from wake_listener import WakeWordListener

    with wave.open(os.path.join(os.path.dirname(__file__), "data", "hey_friday.wav")) as clip:  # synthesized
        name = np.frombuffer(clip.readframes(clip.getnframes()), dtype=np.int16)
    model = OpenWakeWordModel(os.path.join("models", "hey_friday.onnx"), "hey_friday")
    barged = []
    listener = WakeWordListener(wake_models=[model], on_turn_start=lambda *a: None, on_turn_audio=lambda *a: None,
                                on_turn_end_local=lambda *a: None, on_barge_in=lambda: barged.append(1))
    chunks = [name[i:i + 1280].tobytes() for i in range(0, len(name) - 1280, 1280)]
    rng = np.random.default_rng(1)
    quiet = [rng.normal(0, 50, 1280).astype(np.int16).tobytes() for _ in range(25)]
    for chunk in [*quiet, *chunks, *quiet[:3]]:
        listener.process_chunk(chunk)
    assert listener.state == "recording"
    listener.turn_ended(1, dropped=False)
    listener.set_playing(True)
    for chunk in quiet:
        listener.process_chunk(chunk)
    assert not barged
    for chunk in [*chunks, *quiet[:3]]:  # said again over the reply, it does
        listener.process_chunk(chunk)
    assert barged
