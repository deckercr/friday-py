from unittest.mock import MagicMock, patch

from app.llm import QwenCoderLLM


def _fake_stream_chunk(content: str | None):
    return {"choices": [{"delta": ({"content": content} if content is not None else {})}]}


@patch("app.llm.Llama")
def test_generate_yields_text_deltas(mock_llama_cls):
    mock_model = MagicMock()
    mock_model.create_chat_completion.return_value = iter(
        [
            _fake_stream_chunk("Hello"),
            _fake_stream_chunk(" world"),
            _fake_stream_chunk(None),
        ]
    )
    mock_llama_cls.return_value = mock_model

    llm = QwenCoderLLM(model_path="fake.gguf", n_ctx=4096, n_gpu_layers=-1)
    deltas = list(llm.generate([{"role": "user", "content": "hi"}]))

    assert deltas == ["Hello", " world"]
    mock_llama_cls.assert_called_once_with(
        model_path="fake.gguf", n_ctx=4096, n_gpu_layers=-1, verbose=False
    )


@patch("app.llm.Llama")
def test_generate_prepends_system_prompt(mock_llama_cls):
    mock_model = MagicMock()
    mock_model.create_chat_completion.return_value = iter([_fake_stream_chunk("ok")])
    mock_llama_cls.return_value = mock_model

    llm = QwenCoderLLM(model_path="fake.gguf", system_prompt="Be terse.")
    list(llm.generate([{"role": "user", "content": "hi"}]))

    call_kwargs = mock_model.create_chat_completion.call_args.kwargs
    assert call_kwargs["messages"][0] == {"role": "system", "content": "Be terse."}
    assert call_kwargs["messages"][1] == {"role": "user", "content": "hi"}
    assert call_kwargs["stream"] is True
