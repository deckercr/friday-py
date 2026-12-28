import asyncio
import json
import stat
import subprocess
import threading

import pytest
from websockets.asyncio.server import serve

import pair
import pairing
import ws_client
from tests.conftest import KEY, server_context


def test_round_trip_is_private(paired):
    assert pairing.load() == paired
    assert stat.S_IMODE(pairing.PAIRING_PATH.stat().st_mode) == 0o600
    assert KEY not in repr(paired)


@pytest.mark.parametrize("change", [{"key": ""}, {"key": "a\nb"}, {"key": 5}, {"certificate": "nonsense"}, {"device": None}])
def test_a_damaged_pairing_is_no_pairing(paired, change):
    data = json.loads(pairing.PAIRING_PATH.read_text())
    pairing.PAIRING_PATH.write_text(json.dumps({**data, **change}))
    assert pairing.load() is None


def _answer(paired, extra=""):
    return extra + json.dumps({"device": "laptop", "key": "new-key", "certificate": paired.certificate}) + "\n"


def test_pairing_over_ssh(paired):
    seen = []

    def run(command, **kwargs):
        seen.append(command)
        return subprocess.CompletedProcess(command, 0, _answer(paired, "a greeting\n"))

    pair.pair("mindforge", "100.64.0.9", run, name="laptop")
    assert seen[0][:5] == ["ssh", "-o", "HostName=100.64.0.9", "--", "mindforge"]
    assert seen[0][5].endswith("app.pairing add laptop")
    assert pairing.load().key == "new-key"


@pytest.mark.parametrize("code, output", [(1, ""), (0, ""), (0, "nonsense"), (0, "{}")])
def test_a_failed_pairing_keeps_the_old_one(paired, code, output):
    with pytest.raises(ValueError):
        pair.pair("mindforge", None, lambda command, **k: subprocess.CompletedProcess(command, code, output), name="x")
    assert pairing.load() == paired


@pytest.mark.parametrize("hostname, name", [("cerberus", "cerberus"), ("Rick's Mac", "Rick-s-Mac"), ("--;", "laptop"), ("x" * 300, "x" * 50)])
def test_device_name(hostname, name):
    made = pair.device_name(hostname, "one")
    assert made.rsplit("-", 1)[0] == name and len(made) <= 64
    assert made == pair.device_name(hostname, "one") != pair.device_name(hostname, "two")


class EchoServer:
    """The backend's WebSocket, encrypted; it answers what it is sent."""

    def __init__(self, folder):
        self.headers, self.port = [], None
        ready = threading.Event()

        async def echo(websocket):
            self.headers.append(websocket.request.headers.get("Authorization"))
            async for message in websocket:
                await websocket.send(message)

        async def main():
            self._stop = asyncio.Event()
            self._loop = asyncio.get_running_loop()
            async with serve(echo, "127.0.0.1", 0, ssl=server_context(folder)) as server:
                self.port = server.sockets[0].getsockname()[1]
                ready.set()
                await self._stop.wait()

        threading.Thread(target=lambda: asyncio.run(main()), daemon=True).start()
        assert ready.wait(5)

    def stop(self):
        self._loop.call_soon_threadsafe(self._stop.set)


def test_many_encrypted_connections_all_open_and_answer(certificates, paired):
    # Without tls_socket.py about one in five hung (reading and writing at once).
    server = EchoServer(certificates["mindforge"])
    try:
        for _ in range(100):
            client = ws_client.connect_to_server(f"wss://127.0.0.1:{server.port}/ws/session")
            client._connection.send(b"x" * 100_000)
            assert client._connection.recv(timeout=3) == b"x" * 100_000
            client.close()
        assert set(server.headers) == {f"Bearer {KEY}"}
    finally:
        server.stop()


def test_audio_both_ways_at_once(certificates, paired):
    server = EchoServer(certificates["mindforge"])
    try:
        client = ws_client.connect_to_server(f"wss://127.0.0.1:{server.port}/ws/session")
        sender = threading.Thread(target=lambda: [client._connection.send(i.to_bytes(4, "big") * 640) for i in range(3000)])
        sender.start()
        for i in range(3000):
            assert client._connection.recv(timeout=5) == i.to_bytes(4, "big") * 640
        sender.join()
        client.close()
    finally:
        server.stop()


def test_a_fake_mindforge_gets_nothing(certificates, paired):
    server = EchoServer(certificates["impostor"])
    try:
        with pytest.raises(OSError, match="certificate"):
            ws_client.connect_to_server(f"wss://127.0.0.1:{server.port}/ws/session")
        assert server.headers == []
    finally:
        server.stop()


def test_an_unencrypted_server_is_refused(paired):
    import socket
    with socket.create_server(("127.0.0.1", 0)) as listener:
        got = []

        def take():
            conn, _ = listener.accept()
            with conn:
                got.append(conn.recv(4096))
                conn.sendall(b"HTTP/1.1 400 Bad Request\r\n\r\n")

        threading.Thread(target=take, daemon=True).start()
        with pytest.raises(OSError):
            ws_client.connect_to_server(f"wss://127.0.0.1:{listener.getsockname()[1]}/ws/session")
        assert got and KEY.encode() not in got[0]


def test_not_paired_is_an_error_the_tray_handles():
    with pytest.raises(OSError, match="pair"):
        ws_client.connect_to_server("wss://127.0.0.1:1/ws/session", open_ipv4=lambda *a: None)
