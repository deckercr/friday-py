"""Client for the voice server (voice/): one sentence in, streamed PCM out."""
from collections.abc import Iterator

import httpx

DEFAULT_URL = "http://127.0.0.1:8090"


class VoiceUnavailable(Exception):
    """The voice server gave no audio for this sentence (down, refused, or an error status)."""


class VoiceInterrupted(Exception):
    """The voice server failed after some audio for this sentence was already sent."""


class VoiceServerTTS:
    def __init__(self, base_url: str = DEFAULT_URL, timeout: float = 10.0):
        self._client = httpx.Client(base_url=base_url, timeout=timeout)

    def speak(self, text: str, speed: float = 0.9) -> Iterator[tuple[int, bytes]]:
        started = False
        try:
            with self._client.stream("POST", "/speak", json={"text": text, "speed": speed}) as response:
                if response.status_code != 200:
                    raise VoiceUnavailable(f"voice server answered {response.status_code}")
                rate = int(response.headers["x-sample-rate"])
                carry = b""  # a 16-bit sample can be split across reads
                for piece in response.iter_bytes():
                    data = carry + piece
                    even = len(data) - len(data) % 2
                    carry = data[even:]
                    if even:
                        started = True
                        yield (rate, data[:even])
        except (httpx.HTTPError, KeyError, ValueError) as exc:
            if started:
                raise VoiceInterrupted(str(exc)) from exc
            raise VoiceUnavailable(str(exc)) from exc
