import asyncio
import subprocess

import pytest

from gate import web
from gate.main import watch_size
from gate.web import WebGate, is_public


@pytest.mark.parametrize("address", [
    "127.0.0.1", "127.8.8.8", "0.0.0.0", "10.0.0.4", "172.16.3.1", "192.168.2.1", "169.254.1.2", "169.254.169.254",
    "100.64.0.1", "100.127.255.254", "224.0.0.251", "239.1.2.3", "255.255.255.255", "192.0.2.1", "198.18.0.1",
    "::1", "fe80::1", "fc00::1", "::ffff:192.168.0.1", "2606:4700::1111", "64:ff9b::c0a8:1", "2002:c0a8:1::1",
    "", "localhost", "0x7f.1", "127.1", "2130706433"])
def test_nothing_at_home_is_public(address):
    assert not is_public(address)


def test_public_addresses_except_our_own():
    assert is_public("93.184.215.14") and is_public("1.1.1.1")
    assert not is_public("93.184.215.14", frozenset({"93.184.215.14"}))


class Site:
    """Stands in for the internet: says what was sent to it, then hangs up."""

    def __init__(self):
        self.reached, self.got = [], b""

    async def start(self):
        self.server = await asyncio.start_server(self._answer, "127.0.0.1", 0)
        self.port = self.server.sockets[0].getsockname()[1]

    async def _answer(self, reader, writer):
        self.got = await reader.read(4096)
        writer.write(b"HTTP/1.1 200 OK\r\n\r\nhello")
        await writer.drain()
        writer.close()

    async def connect(self, address, port):
        self.reached.append((address, port))
        return await asyncio.open_connection("127.0.0.1", self.port)


NAMES = {"mobile.events.data.microsoft.com": ["93.184.215.14"], "site.example": ["93.184.215.14"], "home.example": ["192.168.2.1"], "both.example": ["93.184.215.14", "10.0.0.1"],
         "house.example": ["81.2.69.142"], "192.168.2.1": ["192.168.2.1"], "0x7f.1": ["127.0.0.1"]}


def ask(tmp_path, request, own=lambda: frozenset({"81.2.69.142"}), names=NAMES):
    async def go():
        site = Site()
        await site.start()

        async def resolve(host):
            return names.get(host, [])
        gate = WebGate(resolve=resolve, own=own, connect=site.connect)
        server = await gate.serve(tmp_path / "web.sock")
        reader, writer = await asyncio.open_unix_connection(str(tmp_path / "web.sock"))
        writer.write(request)
        if request.startswith(b"CONNECT"):
            head = await reader.readuntil(b"\r\n\r\n")
            if b" 200 " in head:
                writer.write(b"secret bytes")
        else:
            head = b""
        writer.write_eof()
        answer = head + await reader.read()
        writer.close()
        server.close()
        site.server.close()
        return answer, site
    return asyncio.run(asyncio.wait_for(go(), 10))


def test_a_secure_page_goes_through_untouched(tmp_path):
    answer, site = ask(tmp_path, b"CONNECT site.example:443 HTTP/1.1\r\nHost: site.example:443\r\n\r\n")
    assert answer.endswith(b"hello") and site.got == b"secret bytes"
    assert site.reached == [("93.184.215.14", 443)]  # the address that was checked, not the name again


def test_a_plain_page_is_asked_for_afresh(tmp_path):
    answer, site = ask(tmp_path, b"GET http://site.example/a?b=1 HTTP/1.1\r\nHost: 192.168.2.1\r\nAccept: */*\r\n"
                                 b"Proxy-Authorization: x\r\n\r\nGET /second HTTP/1.1\r\n\r\n")
    assert answer.endswith(b"hello") and site.reached == [("93.184.215.14", 80)]
    assert site.got == b"GET /a?b=1 HTTP/1.1\r\nHost: site.example\r\nAccept: */*\r\nConnection: close\r\n\r\n"


@pytest.mark.parametrize("request_line", [
    "CONNECT home.example:443", "CONNECT both.example:443", "CONNECT house.example:443", "CONNECT 192.168.2.1:443",
    "CONNECT 0x7f.1:443", "CONNECT nowhere.example:443", "CONNECT site.example:22", "CONNECT site.example:8000",
    "CONNECT site.example", "CONNECT :443", "CONNECT [::1]:443", "GET http://home.example/", "GET http://site.example:8000/",
    "GET https://site.example/", "GET /", "GET ftp://site.example/", "POST http://site.example/", "GET http://site.example:x/",
    "nonsense", "CONNECT mobile.events.data.microsoft.com:443"])
def test_everything_else_is_refused(tmp_path, request_line):
    answer, site = ask(tmp_path, f"{request_line} HTTP/1.1\r\nHost: site.example\r\n\r\n".encode())
    assert answer.startswith(b"HTTP/1.1 403") and site.reached == []


def test_our_own_addresses_are_not_forgotten(monkeypatch):
    answers = [frozenset({"81.2.69.142"}), frozenset({"81.2.69.143"})]
    gate = WebGate(own=lambda: answers.pop(0))
    monkeypatch.setattr(web, "OWN_ADDRESSES_SECONDS", -1)
    monkeypatch.setattr(web, "ASK_AGAIN_SECONDS", -1)

    async def go():
        await gate._known_own()
        return await gate._known_own()
    assert asyncio.run(go()) == {"81.2.69.142", "81.2.69.143"} and answers == []


def _unknown():
    raise LookupError("not yet")


def test_no_websites_until_our_own_addresses_are_known(tmp_path):
    answer, site = ask(tmp_path, b"CONNECT site.example:443 HTTP/1.1\r\n\r\n", own=_unknown)
    assert answer.startswith(b"HTTP/1.1 403") and site.reached == []


def test_known_addresses_last_a_while_when_asking_fails_and_then_no_longer(monkeypatch):
    answers = [lambda: frozenset({"81.2.69.142"}), _unknown, _unknown]
    gate = WebGate(own=lambda: answers.pop(0)())
    monkeypatch.setattr(web, "OWN_ADDRESSES_SECONDS", -1)
    monkeypatch.setattr(web, "ASK_AGAIN_SECONDS", -1)

    async def go():
        await gate._known_own()
        assert await gate._known_own() == {"81.2.69.142"}
        monkeypatch.setattr(web, "OWN_ADDRESSES_STALE_SECONDS", -1)
        with pytest.raises(web.Refused):
            await gate._known_own()
    asyncio.run(go())


@pytest.mark.parametrize("tailscale, known", [
    ('{"Self": {"Addrs": ["81.2.69.142:41641", "192.168.2.1:41641"]}}', True), ('{"Self": {"Addrs": ["192.168.2.1:41641"]}}', False),
    ('{"Self": {"Addrs": null}}', False), ('{"Self": null}', False), ("", False), (None, False)])
def test_half_an_answer_about_our_addresses_never_counts(monkeypatch, tailscale, known):
    def run(command, **kw):
        if command[0] == "ip":
            return subprocess.CompletedProcess(command, 0, '[{"addr_info": [{"local": "192.168.2.1"}]}]')
        if tailscale is None:
            raise subprocess.CalledProcessError(1, command)
        return subprocess.CompletedProcess(command, 0, tailscale)
    monkeypatch.setattr(web.subprocess, "run", run)
    if known:
        assert web.own_addresses() == {"192.168.2.1", "81.2.69.142"}
    else:
        with pytest.raises(LookupError):
            web.own_addresses()


def test_a_site_that_was_tried_is_told_apart_from_a_refusal(tmp_path):
    async def go():
        async def resolve(host):
            return ["93.184.215.14"]

        async def connect(address, port):
            raise ConnectionRefusedError
        server = await WebGate(resolve=resolve, own=frozenset, connect=connect).serve(tmp_path / "web.sock")
        reader, writer = await asyncio.open_unix_connection(str(tmp_path / "web.sock"))
        writer.write(b"CONNECT site.example:443 HTTP/1.1\r\n\r\n")
        answer = await reader.read()
        writer.close()
        server.close()
        return answer
    assert asyncio.run(asyncio.wait_for(go(), 10)).startswith(b"HTTP/1.1 502")


@pytest.mark.parametrize("size, left, stops", [(10, 900, 0), (None, 900, 0), (51, 900, 1), (10, 20, 1), (None, 20, 1)])
def test_a_box_that_grows_too_big_is_stopped(size, left, stops):
    stopped = []

    async def go():
        task = asyncio.ensure_future(watch_size(lambda: size, lambda: left, lambda: stopped.append(1), every=60))
        await asyncio.sleep(0.1)
        task.cancel()
    asyncio.run(go())
    assert len(stopped) == stops
