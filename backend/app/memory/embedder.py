"""HTTP client for the local embedding server (llama.cpp's OpenAI-compatible
/v1/embeddings endpoint, serving Qwen3-Embedding-0.6B on the CPU). Models are
reached over HTTP, never loaded in-process (CLAUDE.md)."""
import httpx

EMBED_DIM = 1024
DEFAULT_EMBED_URL = "http://127.0.0.1:8081"
DEFAULT_EMBED_MODEL = "qwen3-embedding-0.6b"


class EmbeddingUnavailable(Exception):
    """The embedding server could not be reached, failed, or returned bad vectors."""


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

    def embed(self, texts: list[str]) -> list[list[float]]:
        """Embed documents as-is, returning vectors in the order of `texts`."""
        if not texts:
            return []
        body = {"model": self.model, "input": texts}
        try:
            with httpx.Client(timeout=self._timeout_s, transport=self._transport) as client:
                response = client.post(f"{self._base_url}/v1/embeddings", json=body)
        except httpx.HTTPError as exc:
            raise EmbeddingUnavailable(f"embedding server unreachable: {exc}") from exc
        if response.status_code >= 400:
            raise EmbeddingUnavailable(f"embedding server returned HTTP {response.status_code}")
        try:
            items = response.json()["data"]
            ordered = sorted(items, key=lambda item: item["index"])
            vectors = [[float(x) for x in item["embedding"]] for item in ordered]
        except (ValueError, KeyError, TypeError) as exc:
            raise EmbeddingUnavailable(f"embedding server sent malformed data: {exc}") from exc
        if len(vectors) != len(texts):
            raise EmbeddingUnavailable(f"expected {len(texts)} vectors, got {len(vectors)}")
        for vector in vectors:
            if len(vector) != EMBED_DIM:
                raise EmbeddingUnavailable(f"expected {EMBED_DIM} dimensions, got {len(vector)}")
        return vectors
