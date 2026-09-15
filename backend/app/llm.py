from collections.abc import Iterator

from llama_cpp import Llama

_DEFAULT_SYSTEM_PROMPT = (
    "You are Friday, a helpful voice-based coding assistant. Keep "
    "responses concise and suitable for being read aloud."
)


class QwenCoderLLM:
    def __init__(
        self,
        model_path: str,
        n_ctx: int = 8192,
        n_gpu_layers: int = -1,
        system_prompt: str = _DEFAULT_SYSTEM_PROMPT,
    ):
        self._model = Llama(
            model_path=model_path,
            n_ctx=n_ctx,
            n_gpu_layers=n_gpu_layers,
            verbose=False,
        )
        self._system_prompt = system_prompt

    def generate(self, history: list[dict]) -> Iterator[str]:
        messages = [{"role": "system", "content": self._system_prompt}, *history]
        for chunk in self._model.create_chat_completion(messages=messages, stream=True):
            delta = chunk["choices"][0]["delta"].get("content")
            if delta:
                yield delta
