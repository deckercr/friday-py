import json

import httpx
import pytest

from app.llm import SYSTEM_PROMPT, LlmUnavailable, StrataChat


def _sse(*payloads) -> bytes:
    lines = []
    for p in payloads:
        lines.append("data: " + (p if isinstance(p, str) else json.dumps(p)) + "\n\n")
    return "".join(lines).encode()


def _delta(content=None, reasoning=None):
    delta = {}
    if content is not None:
        delta["content"] = content
    if reasoning is not None:
        delta["reasoning_content"] = reasoning
    return {"choices": [{"index": 0, "delta": delta}]}


def _chat(body: bytes, status: int = 200, seen: list | None = None) -> StrataChat:
    def handler(request: httpx.Request) -> httpx.Response:
        if seen is not None:
            seen.append(request)
        return httpx.Response(status, content=body, headers={"content-type": "text/event-stream"})

    return StrataChat(base_url="http://strata", transport=httpx.MockTransport(handler))


def test_generate_streams_content_deltas():
    body = _sse(_delta("Hel"), _delta("lo."), {"choices": [], "usage": {"prompt_tokens": 3}}, "[DONE]")
    assert list(_chat(body).generate([{"role": "user", "content": "hi"}])) == ["Hel", "lo."]


def test_generate_sends_system_prompt_history_and_sampling():
    seen = []
    history = [{"role": "user", "content": "hi"}]
    list(_chat(_sse(_delta("ok"), "[DONE]"), seen=seen).generate(history))

    request = seen[0]
    assert request.url.path == "/v1/chat/completions"
    sent = json.loads(request.content)
    assert sent["messages"][0] == {"role": "system", "content": SYSTEM_PROMPT}
    assert sent["messages"][1:] == history
    assert sent["stream"] is True
    assert sent["model"] == "qwen4-35b-a3b-balanced"
    assert sent["temperature"] == 0.7
    assert sent["top_p"] == 0.8
    assert sent["top_k"] == 20
    assert sent["presence_penalty"] == 1.5
    assert sent["max_tokens"] == 400
    assert sent["chat_template_kwargs"] == {"enable_thinking": False}


def test_generate_ignores_reasoning_content():
    body = _sse(_delta(reasoning="let me think"), _delta("Answer."), "[DONE]")
    assert list(_chat(body).generate([{"role": "user", "content": "hi"}])) == ["Answer."]


def test_generate_raises_unavailable_on_connect_error():
    def handler(request):
        raise httpx.ConnectError("refused", request=request)

    chat = StrataChat(base_url="http://strata", transport=httpx.MockTransport(handler))
    with pytest.raises(LlmUnavailable):
        list(chat.generate([{"role": "user", "content": "hi"}]))


def test_generate_raises_unavailable_on_http_500():
    with pytest.raises(LlmUnavailable):
        list(_chat(b"oops", status=500).generate([{"role": "user", "content": "hi"}]))


def test_generate_raises_unavailable_when_stream_has_no_content():
    body = _sse({"choices": [], "usage": {"prompt_tokens": 3}}, "[DONE]")
    with pytest.raises(LlmUnavailable):
        list(_chat(body).generate([{"role": "user", "content": "hi"}]))


def test_identity_sentence_left_the_system_prompt():
    # What she runs on is now a core fact in memory, not part of the prompt.
    assert "what you run on" not in SYSTEM_PROMPT
    assert "You are Friday" in SYSTEM_PROMPT


def test_leading_system_messages_join_the_system_prompt():
    seen = []
    block = "Things you remember:\n- The user likes tea."
    history = [{"role": "system", "content": block}, {"role": "user", "content": "hi"}]
    list(_chat(_sse(_delta("ok"), "[DONE]"), seen=seen).generate(history))

    sent = json.loads(seen[0].content)
    assert sent["messages"][0] == {"role": "system", "content": SYSTEM_PROMPT + "\n\n" + block}
    assert [m for m in sent["messages"][1:] if m["role"] == "system"] == []
    assert sent["messages"][1:] == [{"role": "user", "content": "hi"}]


def test_generate_raises_unavailable_when_stream_ends_without_done():
    # Text arrived, but the stream stopped before Strata's [DONE] marker:
    # the answer was cut off and must not be treated as complete.
    body = _sse({"choices": [{"delta": {"content": "The answer is"}}]})
    chat = _chat(body)
    got = []
    with pytest.raises(LlmUnavailable):
        for delta in chat.generate([{"role": "user", "content": "hi"}]):
            got.append(delta)
    assert got == ["The answer is"]
