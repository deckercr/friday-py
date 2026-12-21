"""Streaming chat client for the main model, served by Strata over its
OpenAI-compatible HTTP API (CLAUDE.md: models are reached over HTTP, never
loaded in-process)."""
import json
from collections.abc import Callable, Iterator

import httpx

DEFAULT_URL = "http://127.0.0.1:8080"
DEFAULT_MODEL = "qwen4-35b-a3b-balanced"
LLM_TIMEOUT_SECONDS = 60
LLM_MAX_TOKENS = 400
# Qwen4's recommended non-thinking sampling (the benchmarked settings).
SAMPLING = {
    "temperature": 0.7,
    "top_p": 0.8,
    "top_k": 20,
    "presence_penalty": 1.5,
    "chat_template_kwargs": {"enable_thinking": False},
}

# Background extraction: slightly cooler, and no presence penalty, which would
# punish JSON for repeating its own keys.
EXTRACT_SAMPLING = {
    "temperature": 0.3,
    "top_p": 0.8,
    "top_k": 20,
    "presence_penalty": 0.0,
    "chat_template_kwargs": {"enable_thinking": False},
}

SYSTEM_PROMPT = (
    "You are Friday, a helpful voice-based coding assistant. Everything you "
    "say is read aloud, so answer in a few short, plain spoken sentences. "
    "Do not use markdown, headings, bullet lists or tables. "
    "When the answer needs code, put it in a fenced code block that names "
    "the language, after your spoken sentences. Code blocks are shown in the "
    "code window and never read aloud, so say briefly that the code is in the "
    "code window instead of describing it line by line. "
    "You can only change your long-term memory when a 'Memory change' note in "
    "your instructions says what was changed. Never say you saved, updated, "
    "moved or forgot something unless such a note says so; if the user asks "
    "for a change and no note says it happened, tell them it didn't change."
)


class LlmUnavailable(Exception):
    """The model server could not be reached, failed, or returned no text."""


class LlmInterrupted(Exception):
    """A background call was abandoned because should_stop() turned true."""


class StrataChat:
    def __init__(
        self,
        base_url: str = DEFAULT_URL,
        model: str = DEFAULT_MODEL,
        timeout_s: float = LLM_TIMEOUT_SECONDS,
        transport: httpx.BaseTransport | None = None,
    ):
        self._base_url = base_url.rstrip("/")
        self._model = model
        self._timeout_s = timeout_s
        self._transport = transport

    def generate(
        self, history: list[dict], should_stop: Callable[[], bool] = lambda: False
    ) -> Iterator[str]:
        """Stream the reply. Once should_stop() is true (checked before the
        request and on every line the server sends) it closes the connection,
        which frees Strata, and raises LlmInterrupted."""
        # Qwen's chat template allows a single system message, and only first:
        # fold any leading system entries (recalled memories) into the prompt.
        system = [SYSTEM_PROMPT]
        rest = list(history)
        while rest and rest[0].get("role") == "system":
            system.append(rest.pop(0)["content"])
        body = {
            "model": self._model,
            "messages": [{"role": "system", "content": "\n\n".join(system)}, *rest],
            "stream": True,
            "max_tokens": LLM_MAX_TOKENS,
            **SAMPLING,
        }
        yield from self._stream(body, require_text=True, should_stop=should_stop)

    def complete(
        self,
        system: str,
        messages: list[dict],
        max_tokens: int,
        should_stop: Callable[[], bool] = lambda: False,
    ) -> str:
        """One background completion with its own system prompt. Streams the
        answer and abandons it (closing the connection, which frees Strata)
        as soon as should_stop() is true, raising LlmInterrupted."""
        body = {
            "model": self._model,
            "messages": [{"role": "system", "content": system}, *messages],
            "stream": True,
            "max_tokens": max_tokens,
            **EXTRACT_SAMPLING,
        }
        return "".join(self._stream(body, require_text=False, should_stop=should_stop))

    def _stream(
        self, body: dict, require_text: bool, should_stop: Callable[[], bool] = lambda: False
    ) -> Iterator[str]:
        if should_stop():
            raise LlmInterrupted("stopped before the request was sent")
        yielded = False
        done = False
        try:
            with httpx.Client(timeout=self._timeout_s, transport=self._transport) as client:
                with client.stream("POST", f"{self._base_url}/v1/chat/completions", json=body) as response:
                    if response.status_code >= 400:
                        raise LlmUnavailable(f"model server returned HTTP {response.status_code}")
                    for line in response.iter_lines():
                        if should_stop():
                            raise LlmInterrupted("stopped while the model was answering")
                        if not line.startswith("data:"):
                            continue
                        data = line[len("data:"):].strip()
                        if data == "[DONE]":
                            done = True
                            break
                        try:
                            content = _content_of(json.loads(data))
                        except (AttributeError, TypeError, KeyError, IndexError) as exc:
                            raise LlmUnavailable(
                                f"model server sent an unexpected chunk: {type(exc).__name__}"
                            ) from exc
                        if content:
                            yielded = True
                            yield content
        except httpx.HTTPError as exc:
            raise LlmUnavailable(f"model server unreachable: {exc}") from exc
        except json.JSONDecodeError as exc:
            raise LlmUnavailable(f"model server sent malformed data: {exc}") from exc
        if require_text and not yielded:
            raise LlmUnavailable("model server returned no text")
        if not done:
            # A clean end without Strata's [DONE] marker means the answer was
            # cut off; don't let it pass as a complete turn.
            raise LlmUnavailable("model stream ended before the answer finished")


def _content_of(chunk: dict) -> str | None:
    """The text delta of one SSE chunk. Raises AttributeError/TypeError when the
    chunk is not shaped like an OpenAI stream chunk."""
    choices = chunk.get("choices") or []
    if not choices:
        return None
    content = (choices[0].get("delta") or {}).get("content")
    if content is not None and not isinstance(content, str):
        raise TypeError(f"content is {type(content).__name__}, not text")
    return content
