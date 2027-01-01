"""A stand-in Mindforge: TLS with its own certificate, and a key it knows."""
import json
import ssl
import subprocess
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

import pairing

KEY = "laptop-key"


def _certificate(folder):
    subprocess.run(["openssl", "req", "-x509", "-newkey", "ec", "-pkeyopt", "ec_paramgen_curve:prime256v1", "-nodes",
                    "-days", "2", "-subj", "/CN=friday-mindforge", "-addext", "subjectAltName=DNS:friday-mindforge",
                    "-keyout", str(folder / "key.pem"), "-out", str(folder / "cert.pem")],
                   check=True, capture_output=True)
    return folder


@pytest.fixture(scope="session")
def certificates(tmp_path_factory):
    return {name: _certificate(tmp_path_factory.mktemp(name)) for name in ("mindforge", "impostor")}


def server_context(folder):
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    context.load_cert_chain(folder / "cert.pem", folder / "key.pem")
    return context


class Backend:
    def __init__(self, folder):
        self.key, self.asked, self.new_key = KEY, [], "new-key"
        self.arrived, self.cut_off = 0, 0  # bytes of the newest body; bodies that never came whole
        self.pending, self.can_switch = None, True  # like Mindforge: a new key counts from its first use
        self.body = json.dumps({"gpu": None, "ram": {}, "cpu": {}}).encode()
        backend = self

        class Handler(BaseHTTPRequestHandler):
            def answer(self):
                left, body = int(self.headers.get("Content-Length") or 0), bytearray()
                while left and (piece := self.rfile.read1(min(left, 65536))):
                    left -= len(piece)
                    body += piece
                    backend.arrived = len(body)
                if left:
                    backend.cut_off += 1
                    return
                backend.asked.append((self.command, self.path, dict(self.headers), bytes(body)))
                status = 200
                sent = self.headers.get("Authorization")
                if backend.pending and backend.can_switch and sent == f"Bearer {backend.pending}":
                    backend.key, backend.pending = backend.pending, None
                if sent != f"Bearer {backend.key}":
                    status = 401
                elif self.headers.get("If-None-Match") == '"v1"':
                    status = 304
                body = backend.body if status == 200 else b""
                if status == 200 and self.path == "/api/devices/new-key":
                    body = json.dumps({"key": backend.new_key}).encode()
                    backend.pending = backend.new_key
                self.send_response(status)
                self.send_header("ETag", '"v1"')
                self.send_header("Content-Type", "text/plain")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            do_GET = do_POST = do_PUT = do_DELETE = answer

            def log_message(self, *args):
                pass

        class Server(ThreadingHTTPServer):
            daemon_threads = True
            context = server_context(folder)

            def finish_request(self, request, client_address):
                with self.context.wrap_socket(request, server_side=True) as secured:
                    super().finish_request(secured, client_address)

            def handle_error(self, request, client_address):
                pass  # a client that hung up on the certificate

        self._server = Server(("127.0.0.1", 0), Handler)
        self.port = self._server.server_address[1]
        threading.Thread(target=self._server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True).start()

    def stop(self):
        self._server.shutdown()
        self._server.server_close()


@pytest.fixture(autouse=True)
def _never_the_real_pairing(monkeypatch, tmp_path):
    monkeypatch.setattr(pairing, "PAIRING_PATH", tmp_path / "pairing.json")


@pytest.fixture
def paired(certificates, _never_the_real_pairing):
    made = pairing.Pairing("laptop", KEY, (certificates["mindforge"] / "cert.pem").read_text())
    pairing.save(made)
    return made


@pytest.fixture
def mindforge(certificates, paired):
    backend = Backend(certificates["mindforge"])
    yield backend
    backend.stop()


@pytest.fixture
def impostor(certificates):
    backend = Backend(certificates["impostor"])
    yield backend
    backend.stop()
