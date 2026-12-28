"""The Friday window's page, served to it from this laptop.

The page lives on Mindforge, behind this laptop's key. The window asks here
(127.0.0.1) instead, and the request goes on, encrypted and with the key, to
whichever address is in use. So the page never holds the key, and its own
address never changes."""
import html
import http.client
import json
import socket
import threading
from collections.abc import Callable
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import unquote

import pairing
from connection import PORT, resolve

PAGE_PORT = 8766
CONNECT_TIMEOUT_SECONDS = 5.0
ANSWER_TIMEOUT_SECONDS = 300.0  # a backup or restore check takes a while
MAX_BODY_BYTES = 1024 * 1024
_REQUEST_HEADERS = ("Accept", "Content-Type", "If-None-Match", "If-Modified-Since")
_ANSWER_HEADERS = ("Content-Type", "Content-Length", "ETag", "Last-Modified", "Cache-Control", "Allow")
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

    def ask(self, method: str, path: str, headers: dict, body: bytes | None):
        """(connection, response) from Mindforge. ValueError worded for the user, or OSError."""
        paired = self._load_pairing()
        if paired is None:
            raise ValueError(NOT_PAIRED)
        host = self.target()
        address = resolve(host) if host else None
        if address is None:
            raise ValueError(f"{host or 'Mindforge'} wasn't found on the network.")
        sock = socket.create_connection((address, self._target_port), timeout=CONNECT_TIMEOUT_SECONDS)
        connection = http.client.HTTPConnection(address, self._target_port)
        connection.sock = paired.secure(sock, CONNECT_TIMEOUT_SECONDS)
        connection.sock.settimeout(ANSWER_TIMEOUT_SECONDS)
        try:
            connection.request(method, path, body=body, headers={**headers, **paired.headers})
            return connection, connection.getresponse()
        except BaseException:
            connection.close()
            raise


class _Handler(BaseHTTPRequestHandler):
    owner: PageProxy
    timeout = 60

    def log_message(self, *args) -> None:
        pass

    def do_GET(self) -> None:
        self._forward()

    def do_POST(self) -> None:
        self._forward(changes=True)

    do_PUT = do_POST

    def _forward(self, changes: bool = False) -> None:
        own = self.owner.origin
        # Another web page can point a name of its own at 127.0.0.1, or post
        # here blindly: only Friday's page gets through.
        if self.headers.get("Host") != own.removeprefix("http://") or (changes and self.headers.get("Origin") != own):
            self._answer(403, "application/json", b'{"detail":"Only Friday\'s own window may do that"}')
            return
        if not self.path.startswith(("/app/", "/api/")):
            self._answer(404, "application/json", b'{"detail":"Not Found"}')
            return
        if unquote(self.path.split("?")[0]).rstrip("/") == "/api/devices/new-key":
            # Its answer is a key: the tray asks for that itself. Decoded first,
            # as Mindforge does, or %6eew-key would slip past.
            self._answer(403, "application/json", b'{"detail":"Only the tray app may do that"}')
            return
        body = None
        if changes:
            try:
                size = int(self.headers.get("Content-Length") or 0)
            except ValueError:
                size = -1
            if not 0 <= size <= MAX_BODY_BYTES:
                self._answer(413, "application/json", b'{"detail":"Too much"}')
                return
            body = self.rfile.read(size)
        headers = {name: self.headers[name] for name in _REQUEST_HEADERS if self.headers.get(name)}
        try:
            connection, response = self.owner.ask(self.command, self.path, headers, body)
        except (OSError, ValueError, http.client.HTTPException) as exc:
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
