# client/ws_client.py
import json
import socket
import threading
from collections.abc import Iterator
from urllib.parse import parse_qs, urlsplit

from websockets.protocol import State
from websockets.sync.client import connect

import pairing
from turn_outbox import CALLED, CANCEL, END, TurnOutbox

# The backend runs on Mindforge (the GPU host). FRIDAY_SERVER_URL overrides
# this, e.g. ws://localhost:8000/ws/session for local development.
SERVER_URL = "wss://mindForge.local:8000/ws/session"
RECV_TIMEOUT_SECONDS = 90  # above the backend's 60 s model timeout, so its answer or error still arrives
CONNECT_TIMEOUT_SECONDS = 10
CLOSE_TIMEOUT_SECONDS = 2.0  # a Mindforge that went silent would hold up replies and switching for 10 s


_PROBE_ANSWERS = ("interrupt_confirmed", "resume")
_OUTBOX_POLL_SECONDS = 0.5  # how often a waiting sender checks whether its turn was closed


class FridayClient:
    def __init__(self, connection):
        self._connection = connection
        # A turn's sender thread streams its audio, the reply thread sends
        # turn_start and playback reports, and the mic thread sends barge-in
        # probes; one lock keeps each frame whole.
        self._send_lock = threading.Lock()

    @property
    def closed(self) -> bool:
        return self._connection.state is not State.OPEN

    def close(self) -> None:
        self._connection.close()

    def send_message(self, message: dict) -> None:
        """Send one JSON control message; safe from any thread."""
        with self._send_lock:
            self._connection.send(json.dumps(message))

    def receive_control(self, timeout: float) -> str | None:
        """After a reply's stream has ended, wait up to `timeout` seconds for
        the answer to a barge-in probe: "interrupt_confirmed", "resume", or
        None when nothing (or anything else) arrived."""
        try:
            message = self._connection.recv(timeout=timeout)
        except TimeoutError:
            return None
        if isinstance(message, bytes):
            return None
        kind = json.loads(message).get("type")
        return kind if kind in _PROBE_ANSWERS else None

    def stream_turn(self, outbox: TurnOutbox, mic: str = "unknown") -> Iterator[tuple[str, str | bytes | bool | int | None]]:
        """Stream one turn as it is recorded and yield what comes back.

        Sends turn_start now, then a daemon thread sends the outbox's audio
        as binary frames and its END or CANCEL as end_utterance or
        turn_cancel. Yields ("partial", text) and ("turn_end", dropped) for
        this turn only, then the reply as before. The backend's turn_end
        closes the outbox, so nothing more is sent for this turn."""
        turn_id = outbox.turn_id
        self.send_message(
            {
                "type": "turn_start",
                "turn_id": turn_id,
                "follow_up": outbox.follow_up,
                "pre_roll_bytes": outbox.pre_roll_bytes,
                "pre_roll_voiced_seconds": outbox.pre_roll_voiced_seconds,
                "mic": mic or "unknown",
                "limit": round(outbox.limit),
                **({"level": round(outbox.level)} if outbox.level else {}),
            }
        )
        threading.Thread(target=self._send_turn_audio, args=(outbox,), daemon=True).start()
        def turn_events(kind, parsed):
            if parsed.get("turn_id") != turn_id:
                return  # an earlier turn's: not ours
            if kind == "partial_transcript":
                yield ("partial", parsed["text"])
            else:
                outbox.close()
                yield ("turn_end", bool(parsed["dropped"]))

        try:
            yield from self._read_reply(turn_events)
        finally:
            # However the reply ends (or fails, or is abandoned), the sender stops.
            outbox.close()

    def text_turn(self, text: str, files: "list[str] | tuple" = ()) -> Iterator[tuple[str, str | bytes | bool | int | None]]:
        """Send a typed turn, with the ids of its pictures, and yield the reply (transcript, response_text,
        sample_rate, audio, probe answers, error), ending at response_complete."""
        self.send_message({"type": "text_turn", "text": text, **({"files": list(files)} if files else {})})
        yield from self._read_reply()

    def _read_reply(self, turn_events=None) -> Iterator[tuple[str, str | bytes | bool | int | None]]:
        """Read and yield the reply until response_complete or an error.
        `turn_events(kind, parsed)` handles partial_transcript and turn_end,
        which belong to a streamed turn only; without it they are ignored."""
        while True:
            message = self._connection.recv(timeout=RECV_TIMEOUT_SECONDS)
            if isinstance(message, bytes):
                yield ("audio", message)
                continue
            parsed = json.loads(message)
            kind = parsed["type"]
            if kind in ("partial_transcript", "turn_end"):
                if turn_events is not None:
                    yield from turn_events(kind, parsed)
            elif kind == "voice_id":
                # Who the backend heard; can land at any point of a turn.
                yield ("voice_id", parsed)
            elif kind == "transcript":
                yield ("transcript", parsed["text"])
            elif kind == "response_text":
                yield ("response_text", parsed["text"])
                # Rate of the audio that follows; older servers only sent 16kHz.
                yield ("sample_rate", int(parsed.get("sample_rate", 16000)))
            elif kind == "mind":
                yield ("mind", parsed)
            elif kind == "reading":
                yield ("reading", parsed)
            elif kind == "files":
                if isinstance(parsed.get("ids"), list):
                    yield ("files", [i for i in parsed["ids"] if isinstance(i, str)])
            elif kind == "window":
                yield ("window", parsed.get("qwen"))
            elif kind == "mute":
                yield ("mute", (parsed.get("what"), parsed.get("muted")))
            elif kind == "screen":
                yield ("screen", parsed.get("ticket"))
            elif kind in _PROBE_ANSWERS:
                # The answer to a barge-in probe; can land mid-reply.
                yield (kind, None)
            elif kind == "error":
                yield ("error", parsed["message"])
                return
            elif kind == "response_complete":
                written = parsed.get("written")
                if isinstance(written, str) and written:
                    yield ("written", written)
                tools = parsed.get("tools")
                if isinstance(tools, list):
                    tools = [t for t in tools if isinstance(t, str) and t]
                    if tools:
                        yield ("tools", tools)
                return

    def _send_turn_audio(self, outbox: TurnOutbox) -> None:
        while True:
            item = outbox.get(timeout=_OUTBOX_POLL_SECONDS)
            if item is None:
                if outbox.closed:
                    return
                continue
            if item is END:
                frame = json.dumps({"type": "end_utterance", "turn_id": outbox.turn_id})
            elif item is CANCEL:
                frame = json.dumps({"type": "turn_cancel", "turn_id": outbox.turn_id})
            elif item is CALLED:
                frame = json.dumps({"type": "called", "turn_id": outbox.turn_id})
            else:
                frame = item
            try:
                with self._send_lock:
                    if outbox.closed:
                        return  # the backend ended the turn meanwhile
                    self._connection.send(frame)
            except Exception as exc:  # noqa: BLE001 - the receive loop meets the same broken connection and reports it
                print(f"Stream sender stopped ({exc!r})")
                return
            if item is END or item is CANCEL:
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


def _paired_connection(url: str, sock, parts, port: int, connector):
    """Encrypt first, checking that this is Mindforge, then send the key."""
    paired = pairing.load()
    if paired is None:
        if sock is not None:
            sock.close()
        raise OSError("this laptop isn't paired with Mindforge; run pair.py")
    if sock is None:
        sock = socket.create_connection((parts.hostname, port), timeout=CONNECT_TIMEOUT_SECONDS)
    secured = paired.secure(sock, CONNECT_TIMEOUT_SECONDS)
    # ws, not wss: the socket is encrypted already, by a class that is safe to
    # read and write from two threads (see tls_socket.py).
    return connector(parts._replace(scheme="ws", query=urlsplit(url).query).geturl(), sock=secured, max_queue=None,
                     close_timeout=CLOSE_TIMEOUT_SECONDS, additional_headers=paired.headers)


def connect_to_server(url: str = SERVER_URL, open_ipv4=_ipv4_socket, connector=connect,
                      screens: bool = True) -> FridayClient:
    """screens: this tray has a way to send a picture of the screen."""
    parts = urlsplit(url)
    query = parse_qs(parts.query)
    extra = []
    if "client" not in query:
        # Tells the backend which kind of client this is, for the memory archive.
        extra.append("client=tray")
    if "played" not in query:
        # This client reports how much of each reply was heard ("played"), so
        # the backend keeps a cut-off reply only up to where it was cut.
        extra.append("played=1")
    if "mind" not in query:
        extra.append("mind=1")  # this client shows the lights under her avatar
    if "mutes" not in query:
        extra.append("mutes=1")  # and has switches for her voice and the mic
    if "files" not in query:
        extra.append("files=1")  # and shows the pictures given to her
    if "readings" not in query:
        extra.append("readings=1")  # and shows the sentences to read when she learns a voice
    if screens and "screens" not in query:
        extra.append("screens=1")  # and can take a picture of the screen
    if extra:
        url = parts._replace(query="&".join(filter(None, [parts.query, *extra]))).geturl()
    port = parts.port or (443 if parts.scheme == "wss" else 80)
    sock = open_ipv4(parts.hostname, port, CONNECT_TIMEOUT_SECONDS)
    # The backend sends a reply's audio far faster than it plays, and the app
    # reads it only as fast as it plays. With websockets' default bounded
    # queue the connection then stops reading the socket, misses the server's
    # pongs, and the keepalive check hangs up mid-reply. A reply is a few MB at
    # most, so let it queue in full.
    if parts.scheme == "wss":
        return FridayClient(_paired_connection(url, sock, parts, port, connector))
    if sock is None:
        return FridayClient(connector(url, max_queue=None, close_timeout=CLOSE_TIMEOUT_SECONDS))
    return FridayClient(connector(url, sock=sock, max_queue=None, close_timeout=CLOSE_TIMEOUT_SECONDS))
