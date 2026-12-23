import json

import httpx
import pytest

from app.llm import SYSTEM_PROMPT, LlmInterrupted, LlmUnavailable, StrataChat, ToolCall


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


def _counting_chat(n_chunks: int, seen: list, produced: list, with_done: bool = True) -> StrataChat:
    def stream():
        for i in range(n_chunks):
            produced.append(i)
            yield _sse(_delta(f"c{i} "))
        if with_done:
            yield _sse("[DONE]")

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, content=stream(), headers={"content-type": "text/event-stream"})

    return StrataChat(base_url="http://strata", transport=httpx.MockTransport(handler))


def test_complete_uses_its_own_system_prompt_and_sampling():
    seen, produced = [], []
    _counting_chat(2, seen, produced).complete("EXTRACT", [{"role": "user", "content": "x"}], 100)
    sent = json.loads(seen[0].content)
    assert sent["messages"][0] == {"role": "system", "content": "EXTRACT"}
    assert not any(SYSTEM_PROMPT in m["content"] for m in sent["messages"])
    assert sent["presence_penalty"] == 0.0
    assert sent["temperature"] == 0.3
    assert sent["max_tokens"] == 100


def test_complete_returns_joined_text():
    seen, produced = [], []
    assert _counting_chat(3, seen, produced).complete("S", [], 50) == "c0 c1 c2 "


def test_complete_stops_mid_stream_when_asked():
    seen, produced = [], []
    chat = _counting_chat(10, seen, produced)
    with pytest.raises(LlmInterrupted):
        chat.complete("S", [], 50, should_stop=lambda: len(produced) >= 2)
    assert len(produced) < 10


def test_complete_does_not_send_when_already_stopped():
    seen, produced = [], []
    with pytest.raises(LlmInterrupted):
        _counting_chat(3, seen, produced).complete("S", [], 50, should_stop=lambda: True)
    assert seen == []


def test_complete_without_done_marker_is_unavailable():
    seen, produced = [], []
    with pytest.raises(LlmUnavailable):
        _counting_chat(2, seen, produced, with_done=False).complete("S", [], 50)


@pytest.mark.parametrize("chunk", [
    '"just a string"',
    "[1, 2]",
    '{"choices": "abc"}',
    '{"choices": {"x": 1}}',
    '{"choices": [{"delta": {"content": 5}}]}',
    '{"choices": [{"delta": "text"}]}',
])
def test_malformed_chunk_is_unavailable(chunk):
    with pytest.raises(LlmUnavailable):
        _chat(_sse(chunk, "[DONE]")).complete("S", [], 50)


def test_system_prompt_forbids_claiming_unconfirmed_memory_changes():
    from app.llm import SYSTEM_PROMPT

    assert "Memory change" in SYSTEM_PROMPT
    assert "Never say you saved, updated, moved or forgot" in SYSTEM_PROMPT


def test_system_prompt_answers_a_bare_name_briefly():
    from app.llm import SYSTEM_PROMPT

    assert ("If someone only says your name, answer briefly, like 'Yes? What's up?', "
            "and wait for them to go on.") in SYSTEM_PROMPT


def test_generate_does_not_send_when_already_stopped():
    seen, produced = [], []
    with pytest.raises(LlmInterrupted):
        list(_counting_chat(3, seen, produced).generate([], should_stop=lambda: True))
    assert seen == []


def test_generate_stops_mid_stream_when_asked():
    seen, produced = [], []
    with pytest.raises(LlmInterrupted):
        list(_counting_chat(10, seen, produced).generate(
            [], should_stop=lambda: len(produced) >= 2))
    assert len(produced) < 10


def test_prompt_asks_for_code_blocks_in_the_code_window():
    assert "code window" in SYSTEM_PROMPT
    assert "fenced code block" in SYSTEM_PROMPT
    assert "code blocks." not in SYSTEM_PROMPT


def _tool_delta(index, id=None, name=None, arguments=None):
    call = {"index": index}
    if id is not None:
        call["id"] = id
        call["type"] = "function"
    function = {}
    if name is not None:
        function["name"] = name
    if arguments is not None:
        function["arguments"] = arguments
    if function:
        call["function"] = function
    return {"choices": [{"index": 0, "delta": {"tool_calls": [call]}}]}


def _finish(reason):
    return {"choices": [{"index": 0, "delta": {}, "finish_reason": reason}]}


def test_generate_sends_tools_when_given():
    tools = [{"type": "function", "function": {"name": "weather", "parameters": {}}}]
    seen = []
    list(_chat(_sse(_delta("ok"), "[DONE]"), seen=seen).generate([{"role": "user", "content": "hi"}], tools=tools))
    assert json.loads(seen[0].content)["tools"] == tools

    for empty in (None, []):
        seen.clear()
        list(_chat(_sse(_delta("ok"), "[DONE]"), seen=seen).generate([{"role": "user", "content": "hi"}], tools=empty))
        assert "tools" not in json.loads(seen[0].content)


def test_generate_yields_tool_calls_joined_by_index():
    body = _sse(
        _delta("Let me check."),
        _tool_delta(0, id="call_1", name="weather", arguments=""),
        _tool_delta(0, arguments='{"when":'),
        _tool_delta(0, arguments=' "tomorrow"}'),
        _finish("tool_calls"),
        "[DONE]",
    )
    out = list(_chat(body).generate([{"role": "user", "content": "weather?"}]))
    assert out == ["Let me check.", [ToolCall("call_1", "weather", '{"when": "tomorrow"}')]]


def test_two_tool_calls_in_one_reply():
    body = _sse(
        _tool_delta(1, id="call_b", name="time", arguments="{}"),
        _tool_delta(0, id="call_a", name="date"),
        _tool_delta(0, arguments="{}"),
        _finish("tool_calls"),
        "[DONE]",
    )
    out = list(_chat(body).generate([{"role": "user", "content": "x"}]))
    assert out == [[ToolCall("call_a", "date", "{}"), ToolCall("call_b", "time", "{}")]]


def test_tool_call_without_text_is_not_an_error():
    body = _sse(_tool_delta(0, id="call_1", name="voice_id_status", arguments="{}"), _finish("tool_calls"), "[DONE]")
    out = list(_chat(body).generate([{"role": "user", "content": "x"}]))
    assert out == [[ToolCall("call_1", "voice_id_status", "{}")]]


def test_no_text_and_no_tool_calls_still_raises():
    with pytest.raises(LlmUnavailable, match="model server returned no text"):
        list(_chat(_sse(_finish("stop"), "[DONE]")).generate([{"role": "user", "content": "x"}]))


def test_complete_ignores_tool_calls():
    body = _sse(_delta("a"), _tool_delta(0, id="c", name="n", arguments="{}"), "[DONE]")
    chat = _chat(body)
    assert chat.complete("sys", [{"role": "user", "content": "x"}], 10) == "a"


def test_system_prompt_mentions_tools():
    assert "never guess them" in SYSTEM_PROMPT


def test_system_prompt_forbids_stating_unfetched_live_information():
    assert (
        "Use your tools for live information such as the date, time and weather, "
        "and for voice ID; never guess them, and never state live information you did not "
        "get from a tool during this turn. Before a tool call, say at most a few words, "
        "such as 'Let me check.'; if you say you will check, call the tool right away "
        "instead of answering. Say times without the time zone unless asked."
    ) in SYSTEM_PROMPT


def test_system_prompt_explains_the_voice_tools():
    assert ("To teach, check or tune voice ID, use the voice tools; you can only propose "
            "a match level change, and the person confirms it on a later turn. When a tool "
            "starts an enrolment, the readings are handled for you.") in SYSTEM_PROMPT


def test_generate_sends_tool_choice_only_with_tools():
    tools = [{"type": "function", "function": {"name": "weather", "parameters": {}}}]
    seen = []
    list(_chat(_sse(_delta("ok"), "[DONE]"), seen=seen).generate(
        [{"role": "user", "content": "hi"}], tools=tools, tool_choice="required"))
    assert json.loads(seen[0].content)["tool_choice"] == "required"
    seen = []
    list(_chat(_sse(_delta("ok"), "[DONE]"), seen=seen).generate(
        [{"role": "user", "content": "hi"}], tool_choice="required"))
    assert "tool_choice" not in json.loads(seen[0].content)


def test_generate_with_think_sends_thinking_sampling_and_more_tokens():
    seen = []
    list(_chat(_sse(_delta("ok"), "[DONE]"), seen=seen).generate(
        [{"role": "user", "content": "hi"}], think=True))
    sent = json.loads(seen[0].content)
    assert sent["chat_template_kwargs"] == {"enable_thinking": True}
    assert sent["temperature"] == 0.6
    assert sent["top_p"] == 0.95
    assert sent["top_k"] == 20
    assert sent["presence_penalty"] == 0.0
    assert sent["max_tokens"] == 1500


def test_thinking_stream_yields_only_the_answer():
    # The shape Strata 0.2.32 streams with enable_thinking (seen live).
    body = _sse({"choices": [{"index": 0, "delta": {"role": "assistant", "content": ""}}]},
                _delta(reasoning="The"), _delta(reasoning=" user asks."),
                _delta("17 times 3"), _delta(" is 51."), "[DONE]")
    out = list(_chat(body).generate([{"role": "user", "content": "hi"}], think=True))
    assert "".join(out) == "17 times 3 is 51."


def test_thinking_then_a_tool_call_yields_only_the_call():
    body = _sse(_delta(reasoning="Call the tool."),
                {"choices": [{"index": 0, "delta": {"tool_calls": [
                    {"index": 0, "id": "c1", "function": {"name": "set_my_name",
                                                          "arguments": '{"name":"Rick"}'}}]}}]},
                "[DONE]")
    out = list(_chat(body).generate([{"role": "user", "content": "hi"}], think=True))
    assert out == [[ToolCall("c1", "set_my_name", '{"name":"Rick"}')]]


def test_think_tags_in_content_are_stripped_even_when_split():
    body = _sse(_delta("<thi"), _delta("nk>plan the"), _delta(" answer</th"), _delta("ink>Hello"),
                _delta(" there."), "[DONE]")
    assert "".join(_chat(body).generate([{"role": "user", "content": "hi"}], think=True)) == "Hello there."


def test_a_stray_closing_think_tag_is_dropped():
    body = _sse(_delta("Sure.</think> Done"), _delta(" now <b>ok</b>"), "[DONE]")
    assert "".join(_chat(body).generate([{"role": "user", "content": "hi"}], think=True)) \
        == "Sure. Done now <b>ok</b>"


def test_text_ending_like_a_tag_start_is_kept_at_the_end():
    body = _sse(_delta("a < b and x <"), "[DONE]")
    assert "".join(_chat(body).generate([{"role": "user", "content": "hi"}], think=True)) == "a < b and x <"


def test_an_ordinary_reply_keeps_think_like_text():
    body = _sse(_delta("Use a <think> tag."), _delta(" Then </think>."), "[DONE]")
    assert "".join(_chat(body).generate([{"role": "user", "content": "hi"}])) \
        == "Use a <think> tag. Then </think>."


def test_complete_keeps_think_like_text():
    body = _sse(_delta('{"a": "<think>x</think>"}'), "[DONE]")
    assert _chat(body).complete("sys", [{"role": "user", "content": "hi"}], 50) \
        == '{"a": "<think>x</think>"}'
