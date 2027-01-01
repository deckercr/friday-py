"""The Friday window's page, served to it from this laptop.

The page lives on Mindforge, behind this laptop's key. The window asks here
(127.0.0.1) instead, and the request goes on, encrypted and with the key, to
whichever address is in use. So the page never holds the key, and its own
address never changes."""
import html
import http.client
import json
import re
import socket
import threading
from collections.abc import Callable
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, unquote

import pairing
from connection import PORT, resolve

PAGE_PORT = 8766
CONNECT_TIMEOUT_SECONDS = 5.0
ANSWER_TIMEOUT_SECONDS = 300.0  # a backup or restore check takes a while
MAX_BODY_BYTES = 1024 * 1024
UPLOAD_PATH = "/api/files"  # a picture or document for her
MAX_UPLOAD_BYTES = 25 * 1024 * 1024
AVATAR_UPLOAD_PATH = "/api/avatars"  # with ?name=
MAX_AVATAR_BYTES = 100 * 1024 * 1024
_REQUEST_HEADERS = ("Accept", "Content-Type", "If-None-Match", "If-Modified-Since")
_ANSWER_HEADERS = ("Content-Type", "Content-Length", "ETag", "Last-Modified", "Cache-Control", "Allow", "X-Content-Type-Options")
SHOT_PATH = "/api/screen/"  # with a ticket: a picture of this laptop's screen
SCREEN_PATH = "/api/qwen/screen"  # Qwen Code's screen, the one WebSocket the page may open here
SCREEN_STARTS = ("attach", "new", "continue")
SCREEN_QUIET_SECONDS = 90.0  # the page and Mindforge both say they are there every 20 s
NOT_PAIRED = "This laptop isn't paired with Mindforge yet. In the client folder, run: uv run python pair.py"

_PROBLEM_PAGE = """<!DOCTYPE html><html><head><meta charset="utf-8"><meta http-equiv="refresh" content="3">
<title>Friday</title><style>body{{background:#171a21;color:#dfe3ea;font:15px sans-serif;display:flex;height:100vh;
margin:0;align-items:center;justify-content:center;text-align:center}}p{{color:#6f788a;max-width:34em}}</style></head>
<body><div><h2>Can't open Friday yet</h2><p>{problem}</p>
<p>This page keeps trying. You can choose the connection in Friday's tray menu.</p></div></body></html>"""


class PageProxy:
    def __init__(self, port: int = PAGE_PORT, target_port: int = PORT, load_pairing=pairing.load):
        """`target` is the address in use; the app sets it."""
        self.target: Callable[[], str] = lambda: ""
        self._target_port = target_port
        self._load_pairing = load_pairing
        proxy = self

        class Handler(_Handler):
            owner = proxy

        try:
            self._server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
        except OSError as exc:
            print(f"Port {port} is taken ({exc}); the window uses another one")
            self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self._server.daemon_threads = True
        self.origin = f"http://127.0.0.1:{self._server.server_address[1]}"

    def start(self) -> None:
        threading.Thread(target=self._server.serve_forever, daemon=True, name="friday-page").start()

    def stop(self) -> None:
        self._server.shutdown()
        self._server.server_close()

    def open(self):
        """(address, socket, pairing) for Mindforge, checked and encrypted. ValueError worded for the user, or OSError."""
        paired = self._load_pairing()
        if paired is None:
            raise ValueError(NOT_PAIRED)
        host = self.target()
        address = resolve(host) if host else None
        if address is None:
            raise ValueError(f"{host or 'Mindforge'} wasn't found on the network.")
        sock = socket.create_connection((address, self._target_port), timeout=CONNECT_TIMEOUT_SECONDS)
        return address, paired.secure(sock, CONNECT_TIMEOUT_SECONDS), paired

    def ask(self, method: str, path: str, headers: dict, body: "bytes | _Coming | None", timeout: float = ANSWER_TIMEOUT_SECONDS):
        """(connection, response) from Mindforge. Errors as in open()."""
        address, sock, paired = self.open()
        connection = http.client.HTTPConnection(address, self._target_port)
        connection.sock = sock
        connection.sock.settimeout(timeout)
        try:
            connection.request(method, path, body=body, headers={**headers, **paired.headers})
            return connection, connection.getresponse()
        except BaseException:
            connection.close()
            raise

    def fetch(self, method: str, path: str, body: dict | None = None, timeout: float = 10.0) -> bytes:
        """The tray's own question to Mindforge. ValueError when it says no, or errors as in ask()."""
        sent = json.dumps(body).encode() if body is not None else None
        connection, response = self.ask(method, path, {"Content-Type": "application/json"} if sent else {}, sent, timeout)
        try:
            answer = response.read()
        finally:
            connection.close()
        if response.status != 200:
            raise ValueError(f"Mindforge answered {response.status}")
        return answer

    def send(self, method: str, path: str, body: bytes | None = None, timeout: float = 10.0) -> int:
        """The tray's own bytes to Mindforge, and the status it answers. Errors as in ask()."""
        headers = {"Content-Type": "application/octet-stream"} if body is not None else {}
        connection, response = self.ask(method, path, headers, body, timeout)
        connection.close()
        return response.status


class _Coming:
    """A body handed on while the page still sends it, so the progress the page
    shows is how far it really is."""

    def __init__(self, source, size: int):
        self._source, self._left = source, size
        self.broken = False  # the page went away in the middle

    def read(self, size: int = -1) -> bytes:
        piece = b""
        if self._left:
            try:
                piece = self._source.read1(min(self._left, size if size > 0 else 65536))
            except OSError:
                pass
            if not piece:
                self.broken = True
                raise ConnectionError("the page stopped sending")
        self._left -= len(piece)
        return piece

    def finish(self) -> None:
        """Take the rest: a page that is still sending hears no answer."""
        try:
            while self.read():
                pass
        except OSError:
            pass


class _Handler(BaseHTTPRequestHandler):
    owner: PageProxy
    timeout = 60

    def log_message(self, *args) -> None:
        pass

    def do_GET(self) -> None:
        self._forward()

    def do_POST(self) -> None:
        self._forward(changes=True)

    do_PUT = do_DELETE = do_POST

    def _forward(self, changes: bool = False) -> None:
        own = self.owner.origin
        # Another web page can point a name of its own at 127.0.0.1, or post
        # here blindly: only Friday's page gets through.
        if self.headers.get("Host") != own.removeprefix("http://") or (changes and self.headers.get("Origin") != own):
            self._answer(403, "application/json", b'{"detail":"Only Friday\'s own window may do that"}')
            return
        if self.headers.get("Upgrade") is not None:
            self._screen()
            return
        if not self.path.startswith(("/app/", "/api/")):
            self._answer(404, "application/json", b'{"detail":"Not Found"}')
            return
        plain = unquote(self.path.split("?")[0]).rstrip("/")
        if "#" in self.path or plain == "/api/devices/new-key" or f"{plain}/".startswith(SHOT_PATH):
            # Its answer is a key: the tray asks for that itself. Decoded first,
            # as Mindforge does, or %6eew-key would slip past. Mindforge drops
            # what follows a "#", which no browser sends: new-key#x would too.
            # A picture of the screen comes from the tray alone as well.
            self._answer(403, "application/json", b'{"detail":"Only the tray app may do that"}')
            return
        body = None
        if changes:
            try:
                size = int(self.headers.get("Content-Length") or 0)
            except ValueError:
                size = -1
            upload = self.command == "POST" and self.path == UPLOAD_PATH
            most, too_much = MAX_BODY_BYTES, b'{"detail":"Too much"}'
            avatar = self.command == "POST" and self.path.partition("?")[0] == AVATAR_UPLOAD_PATH
            if avatar:
                most, too_much = MAX_AVATAR_BYTES, b'{"detail":"That file is too big, 100 MB is the most."}'
            elif upload:
                most, too_much = MAX_UPLOAD_BYTES, b'{"detail":"That file is too big, 25 MB is the most."}'
            if not 0 <= size <= most:
                self.close_connection = True  # what it still sends is not another request
                self._answer(413, "application/json", too_much)
                return
            body = _Coming(self.rfile, size) if avatar else self.rfile.read(size)
        headers = {name: self.headers[name] for name in _REQUEST_HEADERS if self.headers.get(name)}
        if changes and upload and self.headers.get("X-File-Name"):
            headers["X-File-Name"] = self.headers["X-File-Name"]
        if isinstance(body, _Coming):
            headers["Content-Length"] = str(size)
        try:
            connection, response = self.owner.ask(self.command, self.path, headers, body)
        except (OSError, ValueError, http.client.HTTPException) as exc:
            if isinstance(body, _Coming):
                body.finish()
                if body.broken:
                    self.close_connection = True
                    return
            self._problem(str(exc) if type(exc) is ValueError else f"Mindforge isn't answering ({exc}).")
            return
        try:
            if response.status == 401:
                response.read()
                self._problem("Mindforge doesn't accept this laptop's key. Pair it again: uv run python pair.py")
                return
            self.send_response(response.status)
            for name in _ANSWER_HEADERS:
                if response.getheader(name) is not None:
                    self.send_header(name, response.getheader(name))
            self.end_headers()
            while piece := response.read(65536):
                self.wfile.write(piece)
        except (OSError, http.client.HTTPException) as exc:
            print(f"The window's page was cut short ({exc!r})")
        finally:
            connection.close()

    def _screen(self) -> None:
        """Pass Qwen Code's screen through. What is typed there reaches a command
        line, and any web page may open a WebSocket to 127.0.0.1, so here the
        page must also say it is Friday's own (browsers always send Origin)."""
        path, _, query = self.path.partition("?")
        start = parse_qs(query).get("start", ["attach"])[0]
        key = self.headers.get("Sec-WebSocket-Key") or ""
        if self.command != "GET" or self.headers.get("Origin") != self.owner.origin or path != SCREEN_PATH \
                or start not in SCREEN_STARTS or self.headers.get("Upgrade").lower() != "websocket" \
                or self.headers.get("Sec-WebSocket-Version") != "13" or not re.fullmatch(r"[A-Za-z0-9+/]{22}==", key):
            self._answer(403, "application/json", b'{"detail":"Only Friday\'s own window may do that"}')
            return
        try:
            address, far, paired = self.owner.open()
        except (OSError, ValueError) as exc:
            self._problem(str(exc) if type(exc) is ValueError else f"Mindforge isn't answering ({exc}).")
            return
        try:
            asked = {"Host": address, "Upgrade": "websocket", "Connection": "Upgrade", "Sec-WebSocket-Version": "13",
                     "Sec-WebSocket-Key": key, **paired.headers}
            far.settimeout(ANSWER_TIMEOUT_SECONDS)
            far.sendall(f"GET {SCREEN_PATH}?start={start} HTTP/1.1\r\n".encode()
                        + "".join(f"{name}: {value}\r\n" for name, value in asked.items()).encode() + b"\r\n")
            head = b""
            try:
                while b"\r\n\r\n" not in head and len(head) < 16384 and (piece := far.recv(4096)):
                    head += piece
            except TimeoutError:
                self._problem("Mindforge didn't answer in time.")
                return
            head, _, early = head.partition(b"\r\n\r\n")
            accept = re.search(rb"(?im)^sec-websocket-accept:[ \t]*([A-Za-z0-9+/=]+)[ \t]*\r?$", head)
            if not re.match(rb"HTTP/1\.1 101\b", head) or accept is None:
                self._problem("Mindforge didn't open Qwen Code's screen.")
                return
            self.wfile.write(b"HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\nConnection: Upgrade\r\n"
                             b"Sec-WebSocket-Accept: " + accept[1] + b"\r\n\r\n" + early)
            far.settimeout(SCREEN_QUIET_SECONDS)
            self.connection.settimeout(SCREEN_QUIET_SECONDS)
            typed = threading.Thread(target=self._pass, args=(self.rfile.read1, far.sendall, far), daemon=True, name="friday-screen")
            typed.start()
            self._pass(far.recv, self.wfile.write, far)
            typed.join(5)
        except OSError as exc:
            print(f"Qwen Code's screen was cut short ({exc!r})")
        finally:
            self.close_connection = True
            far.close()

    def _pass(self, read, write, far) -> None:
        """One direction, until either end goes; then both are closed."""
        try:
            while piece := read(65536):
                write(piece)
        except (OSError, ValueError):
            pass
        for end in (far, self.connection):
            try:
                end.shutdown(socket.SHUT_RDWR)
            except (OSError, ValueError):
                pass

    def _problem(self, text: str) -> None:
        if self.path.startswith("/api/"):
            self._answer(502, "application/json", json.dumps({"detail": text}).encode())
        else:
            self._answer(502, "text/html; charset=utf-8", _PROBLEM_PAGE.format(problem=html.escape(text)).encode())

    def _answer(self, status: int, kind: str, body: bytes) -> None:
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        try:
            self.wfile.write(body)
        except OSError:
            pass
