import json

import httpx
import pytest

from app.memory.embedder import EMBED_DIM, EmbeddingClient, EmbeddingRejected, EmbeddingUnavailable


def _vector(seed: float) -> list[float]:
    return [seed] * EMBED_DIM


def _client(handler, seen: list | None = None) -> EmbeddingClient:
    def wrapped(request: httpx.Request) -> httpx.Response:
        if seen is not None:
            seen.append(request)
        return handler(request)

    return EmbeddingClient(base_url="http://embed", transport=httpx.MockTransport(wrapped))


def test_returns_vectors_in_input_order():
    payload = {
        "model": "qwen3-embedding-0.6b",
        "data": [
            {"index": 1, "embedding": _vector(2.0)},
            {"index": 0, "embedding": _vector(1.0)},
        ],
    }
    client = _client(lambda request: httpx.Response(200, json=payload))

    assert client.embed(["a", "b"]) == [_vector(1.0), _vector(2.0)]


def test_sends_model_and_inputs():
    seen = []
    payload = {"data": [{"index": 0, "embedding": _vector(0.5)}, {"index": 1, "embedding": _vector(0.5)}]}
    client = _client(lambda request: httpx.Response(200, json=payload), seen=seen)

    client.embed(["a", "b"])

    request = seen[0]
    assert request.url.path == "/v1/embeddings"
    assert json.loads(request.content) == {"model": "qwen3-embedding-0.6b", "input": ["a", "b"]}


@pytest.mark.parametrize("status", [500, 503, 404, 401])
def test_server_side_http_error_raises_unavailable_not_rejected(status):
    client = _client(lambda request: httpx.Response(status, content=b"oops"))

    with pytest.raises(EmbeddingUnavailable) as raised:
        client.embed(["a"])
    assert not isinstance(raised.value, EmbeddingRejected)


@pytest.mark.parametrize("status", [400, 413, 422])
def test_input_rejection_raises_rejected(status):
    client = _client(lambda request: httpx.Response(status, content=b"bad input"))

    with pytest.raises(EmbeddingRejected):
        client.embed([""])


def test_connection_error_raises_unavailable_not_rejected():
    def handler(request):
        raise httpx.ConnectError("refused", request=request)

    with pytest.raises(EmbeddingUnavailable) as raised:
        _client(handler).embed(["a"])
    assert not isinstance(raised.value, EmbeddingRejected)


def test_timeout_raises_unavailable_not_rejected():
    def handler(request):
        raise httpx.ReadTimeout("slow", request=request)

    with pytest.raises(EmbeddingUnavailable) as raised:
        _client(handler).embed(["a"])
    assert not isinstance(raised.value, EmbeddingRejected)


def test_wrong_dimension_raises_unavailable():
    payload = {"data": [{"index": 0, "embedding": [0.1, 0.2, 0.3]}]}
    client = _client(lambda request: httpx.Response(200, json=payload))

    with pytest.raises(EmbeddingUnavailable, match="expected 1024 dimensions, got 3"):
        client.embed(["a"])


def test_empty_input_makes_no_request():
    def handler(request):
        raise AssertionError("transport must not be called for empty input")

    assert _client(handler).embed([]) == []


def _ok_vector() -> list[float]:
    return [0.5] * EMBED_DIM


@pytest.mark.parametrize(
    "body",
    [
        b"not json at all",
        b'{"model": "x"}',
        b'{"data": "abc"}',
        b'{"data": null}',
        b'{"data": {"index": 0, "embedding": []}}',
        b'{"data": [{"embedding": [0.5]}]}',
        b'{"data": [{"index": 0}]}',
        b'{"data": [{"index": 0, "embedding": 5}]}',
        b'{"data": [{"index": 0, "embedding": ["x"]}]}',
        b'{"data": [{"index": 0, "embedding": [null]}]}',
        b'"just a string"',
    ],
)
def test_malformed_payload_raises_rejected(body: bytes):
    client = _client(lambda request: httpx.Response(200, content=body))

    with pytest.raises(EmbeddingRejected):
        client.embed(["a"])


def test_count_mismatch_raises_unavailable():
    payload = {"data": [{"index": 0, "embedding": _ok_vector()}]}
    client = _client(lambda request: httpx.Response(200, json=payload))

    with pytest.raises(EmbeddingUnavailable, match="expected 2 vectors, got 1"):
        client.embed(["a", "b"])


def test_embed_query_sends_the_instruction_prefix():
    seen = []
    payload = {"data": [{"index": 0, "embedding": _vector(0.5)}]}
    client = _client(lambda request: httpx.Response(200, json=payload), seen=seen)

    assert client.embed_query("what's my dog called") == _vector(0.5)

    assert json.loads(seen[0].content)["input"] == [
        "Instruct: Given something a person just said to their voice assistant, retrieve "
        "memories and past conversations that help answer it\nQuery:what's my dog called"
    ]


def test_embed_query_uses_its_own_short_timeout():
    seen = []
    payload = {"data": [{"index": 0, "embedding": _vector(0.5)}]}
    client = _client(lambda request: httpx.Response(200, json=payload), seen=seen)
    client.embed_query("hi")
    assert seen[0].extensions["timeout"]["read"] == 0.25

    def slow(request):
        raise httpx.ReadTimeout("slow", request=request)

    with pytest.raises(EmbeddingUnavailable):
        _client(slow).embed_query("hi")
