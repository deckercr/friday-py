# client/ws_client.py
import json
import socket
from collections.abc import Iterator
from urllib.parse import urlsplit

from websockets.sync.client import connect

# The backend runs on Mindforge (the GPU host). FRIDAY_SERVER_URL overrides
# this, e.g. ws://localhost:8000/ws/session for local development.
SERVER_URL = "ws://mindForge.local:8000/ws/session"
RECV_TIMEOUT_SECONDS = 30
CONNECT_TIMEOUT_SECONDS = 10


class FridayClient:
    def __init__(self, connection):
        self._connection = connection

    def send_utterance(
        self, audio_bytes: bytes, follow_up: bool = False
    ) -> Iterator[tuple[str, str | bytes]]:
        self._connection.send(audio_bytes)
        end = {"type": "end_utterance"}
        if follow_up:
            # Started without the wake word: the server stays quiet if no words were heard.
            end["follow_up"] = True
        self._connection.send(json.dumps(end))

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


def _ipv4_socket(host: str, port: int, timeout: float) -> socket.socket | None:
    """A connected TCP socket to the host's first IPv4 address, or None when
    the name has no IPv4 address. systemd-resolved answers a general mDNS
    lookup of mindForge.local with IPv6 addresses only, while the backend
    listens on IPv4, so a plain connect never reaches it."""
    try:
        infos = socket.getaddrinfo(host, port, socket.AF_INET, socket.SOCK_STREAM)
    except socket.gaierror:
        return None
    if not infos:
        return None
    sock = socket.create_connection(infos[0][4][:2], timeout=timeout)
    # The timeout is for connecting only; left on the socket, websockets'
    # reader hits it after `timeout` quiet seconds and drops the connection.
    sock.settimeout(None)
    return sock


def connect_to_server(url: str = SERVER_URL, open_ipv4=_ipv4_socket, connector=connect) -> FridayClient:
    parts = urlsplit(url)
    sock = open_ipv4(parts.hostname, parts.port or 80, CONNECT_TIMEOUT_SECONDS)
    if sock is None:
        return FridayClient(connector(url))
    return FridayClient(connector(url, sock=sock))
