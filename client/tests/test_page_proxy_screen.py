import socket
import threading

import pytest
from websockets.exceptions import ConnectionClosed
from websockets.sync.client import connect
from websockets.sync.server import serve

import page_proxy
from page_proxy import PageProxy
from tests.conftest import KEY, server_context


@pytest.fixture
def screen(certificates, paired):
    """Mindforge's end of Qwen Code's screen, and the page server in front of it."""
    asked = []

    def session(ws):
        asked.append((ws.request.path, ws.request.headers.get("Authorization"), ws.request.headers.get("Origin")))
        ws.send("hello")
        for message in ws:
            if message == b"end":
                return
            ws.send(message)
        asked.append("left")

    def check(connection, request):
        if request.headers.get("Authorization") != f"Bearer {KEY}":
            return connection.respond(401, "no")

    server = serve(session, "127.0.0.1", 0, ssl=server_context(certificates["mindforge"]), process_request=check, compression=None)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    proxy = PageProxy(port=0, target_port=server.socket.getsockname()[1])
    proxy.target = lambda: "127.0.0.1"
    proxy.start()
    yield proxy, asked
    proxy.stop()
    server.shutdown()


def open_screen(proxy):
    return connect(proxy.origin.replace("http", "ws") + "/api/qwen/screen?start=new", origin=proxy.origin,
                   compression=None, open_timeout=5)


def test_the_screen_goes_through_with_the_key_added(screen):
    proxy, asked = screen
    with open_screen(proxy) as ws:
        assert ws.recv(5) == "hello"
        big = bytes(range(256)) * 2000
        for message in (b"\x03", big, '{"type":"size"}'):
            ws.send(message)
            assert ws.recv(5) == message
    assert asked[0] == ("/api/qwen/screen?start=new", f"Bearer {KEY}", None)
    for _ in range(200):
        if "left" in asked:
            break
        threading.Event().wait(0.01)
    assert asked[-1] == "left"


def test_the_far_end_closing_reaches_the_page(screen):
    with open_screen(screen[0]) as ws:
        ws.recv(5)
        ws.send(b"end")
        with pytest.raises(ConnectionClosed):
            ws.recv(5)


def answer(proxy, path="/api/qwen/screen", **change):
    """The first line that comes back for a hand-written WebSocket request."""
    host = proxy.origin.removeprefix("http://")
    headers = {"Host": host, "Origin": proxy.origin, "Upgrade": "websocket", "Connection": "Upgrade",
               "Sec-WebSocket-Version": "13", "Sec-WebSocket-Key": "dGhlIHNhbXBsZSBub25jZQ=="}
    headers.update({name.replace("_", "-"): value for name, value in change.items()})
    lines = "".join(f"{name}: {value}\r\n" for name, value in headers.items() if value is not None)
    name, port = host.split(":")
    with socket.create_connection((name, int(port)), timeout=5) as sock:
        sock.sendall(f"GET {path} HTTP/1.1\r\n{lines}\r\n".encode())
        return int(sock.recv(4096).split()[1])


def test_a_hand_written_request_is_a_fair_test(screen):
    assert answer(screen[0]) == 101


@pytest.mark.parametrize("origin", ["http://evil.example", "null", "http://127.0.0.1:1", "http://localhost:8766", "", None])
def test_no_other_page_gets_a_command_line(screen, origin):
    assert answer(screen[0], Origin=origin) == 403 and screen[1] == []


@pytest.mark.parametrize("path", ["/ws/session", "/api/qwen/screen/", "/api/qwen/screen?start=rm", "/api/qwen/%73creen", "/api/status"])
def test_no_other_websocket(screen, path):
    assert answer(screen[0], path) == 403 and screen[1] == []


@pytest.mark.parametrize("change", [{"Host": "evil.example"}, {"Sec_WebSocket_Key": "x\r\n Evil: 1"}, {"Upgrade": "h2c"}, {"Sec_WebSocket_Version": "8"}])
def test_a_bent_request(screen, change):
    assert answer(screen[0], **change) == 403 and screen[1] == []


def test_mindforge_away(screen):
    screen[0]._target_port = 1
    assert answer(screen[0]) == 502


def test_a_refused_key(screen, certificates):
    import pairing
    pairing.save(pairing.Pairing("laptop", "another", (certificates["mindforge"] / "cert.pem").read_text()))
    assert answer(screen[0]) == 502


def test_a_mindforge_that_never_answers_is_given_up_on(certificates, paired, monkeypatch):
    monkeypatch.setattr(page_proxy, "ANSWER_TIMEOUT_SECONDS", 0.3)
    silent = socket.create_server(("127.0.0.1", 0))
    kept = []

    def take():
        kept.append(server_context(certificates["mindforge"]).wrap_socket(silent.accept()[0], server_side=True))

    threading.Thread(target=take, daemon=True).start()
    proxy = PageProxy(port=0, target_port=silent.getsockname()[1])
    proxy.target = lambda: "127.0.0.1"
    proxy.start()
    try:
        assert answer(proxy) == 502
    finally:
        proxy.stop()
        silent.close()
