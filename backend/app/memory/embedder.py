"""HTTP client for the local embedding server (llama.cpp's OpenAI-compatible
/v1/embeddings endpoint, serving Qwen3-Embedding-0.6B on the CPU). Models are
reached over HTTP, never loaded in-process (CLAUDE.md)."""
import httpx

EMBED_DIM = 1024
DEFAULT_EMBED_URL = "http://127.0.0.1:8081"
DEFAULT_EMBED_MODEL = "qwen3-embedding-0.6b"
QUERY_EMBED_TIMEOUT_SECONDS = 0.25
QUERY_INSTRUCTION = (
    "Given something a person just said to their voice assistant, "
    "retrieve memories and past conversations that help answer it"
)


class EmbeddingUnavailable(Exception):
    """The embedding server could not be reached, failed, or returned bad vectors."""


class EmbeddingRejected(EmbeddingUnavailable):
    """The server answered but refused this input (HTTP 400/413/422) or sent back a
    malformed reply. Retrying the same batch will not help, but other input may work.
    Unreachable servers, timeouts, 5xx and other 4xx (a wrong URL, say) stay plain
    EmbeddingUnavailable: they are about the server, not the text, and pass with time."""


# Statuses that mean "this input", not "this server". Anything else that is an
# error (404 from a wrong URL, 401, 5xx) would fail for every message alike.
_INPUT_REJECTED_STATUSES = {400, 413, 422}


class EmbeddingClient:
    def __init__(
        self,
        base_url: str = DEFAULT_EMBED_URL,
        model: str = DEFAULT_EMBED_MODEL,
        timeout_s: float = 10.0,
        transport: httpx.BaseTransport | None = None,
    ):
        self._base_url = base_url.rstrip("/")
        self.model = model
        self._timeout_s = timeout_s
        self._transport = transport

    def embed_query(self, text: str, timeout_s: float = QUERY_EMBED_TIMEOUT_SECONDS) -> list[float]:
        """Embed a search query with Qwen3-Embedding's instruction prefix. The short
        timeout keeps a slow embedder from delaying the spoken reply."""
        return self._embed([f"Instruct: {QUERY_INSTRUCTION}\nQuery:{text}"], timeout_s)[0]

    def embed(self, texts: list[str]) -> list[list[float]]:
        """Embed documents as-is, returning vectors in the order of `texts`."""
        if not texts:
            return []
        return self._embed(texts, self._timeout_s)

    def _embed(self, texts: list[str], timeout_s: float) -> list[list[float]]:
        body = {"model": self.model, "input": texts}
        try:
            with httpx.Client(timeout=timeout_s, transport=self._transport) as client:
                response = client.post(f"{self._base_url}/v1/embeddings", json=body)
        except httpx.HTTPError as exc:
            raise EmbeddingUnavailable(f"embedding server unreachable: {exc}") from exc
        if response.status_code in _INPUT_REJECTED_STATUSES:
            raise EmbeddingRejected(f"embedding server rejected the input: HTTP {response.status_code}")
        if response.status_code >= 400:
            raise EmbeddingUnavailable(f"embedding server returned HTTP {response.status_code}")
        try:
            items = response.json()["data"]
            ordered = sorted(items, key=lambda item: item["index"])
            vectors = [[float(x) for x in item["embedding"]] for item in ordered]
        except (ValueError, KeyError, TypeError) as exc:
            raise EmbeddingRejected(f"embedding server sent malformed data: {exc}") from exc
        if len(vectors) != len(texts):
            raise EmbeddingRejected(f"expected {len(texts)} vectors, got {len(vectors)}")
        for vector in vectors:
            if len(vector) != EMBED_DIM:
                raise EmbeddingUnavailable(f"expected {EMBED_DIM} dimensions, got {len(vector)}")
        return vectors
