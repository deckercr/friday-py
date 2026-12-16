# client/ws_client.py
import json
from collections.abc import Iterator

from websockets.sync.client import connect

# The backend runs on Mindforge (the GPU host). FRIDAY_SERVER_URL overrides
# this, e.g. ws://localhost:8000/ws/session for local development.
SERVER_URL = "ws://mindForge.local:8000/ws/session"
RECV_TIMEOUT_SECONDS = 30


class FridayClient:
    def __init__(self, connection):
        self._connection = connection

    def send_utterance(self, audio_bytes: bytes) -> Iterator[tuple[str, str | bytes]]:
        self._connection.send(audio_bytes)
        self._connection.send(json.dumps({"type": "end_utterance"}))

        while True:
            message = self._connection.recv(timeout=RECV_TIMEOUT_SECONDS)
            if isinstance(message, bytes):
                yield ("audio", message)
                continue
            parsed = json.loads(message)
            if parsed["type"] == "transcript":
                yield ("transcript", parsed["text"])
            elif parsed["type"] == "response_text":
                yield ("response_text", parsed["text"])
            elif parsed["type"] == "error":
                yield ("error", parsed["message"])
                return
            elif parsed["type"] == "response_complete":
                return


def connect_to_server(url: str = SERVER_URL) -> FridayClient:
    return FridayClient(connect(url))
