"""The box's way to public websites: a web proxy that refuses everything at home.

A name is looked up once and the connection goes to the very address that was
checked, so a name can't pass the check and then point somewhere else.
"""
import asyncio
import ipaddress
import json
import logging
import socket
import subprocess
import time
from pathlib import Path
from urllib.parse import urlsplit

MAX_HEAD_BYTES = 64 * 1024
CONNECT_SECONDS = 15
IDLE_SECONDS = 600
MAX_CONNECTIONS = 200
OWN_ADDRESSES_SECONDS = 60
OWN_ADDRESSES_STALE_SECONDS = 600
ASK_AGAIN_SECONDS = 5
# Usage tracking built into libraries her tests load; nothing she needs is there.
TRACKERS = ("events.data.microsoft.com",)
log = logging.getLogger("gate")


class Refused(Exception):
    status = b"403 Forbidden"


class Unanswered(Refused):
    """Allowed and tried, but nobody was there."""
    status = b"502 Bad Gateway"


def is_public(address: str, own: frozenset[str] = frozenset()) -> bool:
    """IPv4 only: at home every device can have a worldwide IPv6 address, so
    an IPv6 address can't show that it isn't one of ours."""
    try:
        ip = ipaddress.IPv4Address(address)
    except ValueError:
        return False
    return ip.is_global and not ip.is_multicast and address not in own


def own_addresses() -> frozenset[str]:
    """This machine's addresses and the one the house has on the internet, as
    Tailscale knows it: a router can answer to that from inside. Raises
    LookupError unless both are known, so half an answer never counts."""
    found = set()
    for command, pick in (
            (["ip", "-j", "-4", "addr"], lambda d: [a["local"] for i in d for a in i.get("addr_info", [])]),
            (["tailscale", "status", "--json"], lambda d: [a.rsplit(":", 1)[0] for a in d["Self"].get("Addrs") or []])):
        try:
            out = subprocess.run(command, capture_output=True, text=True, timeout=5, check=True).stdout
            some = pick(json.loads(out))
        except (OSError, subprocess.SubprocessError, ValueError, KeyError, TypeError, AttributeError) as exc:
            raise LookupError(f"{command[0]} didn't tell this machine's addresses ({exc!r})") from exc
        found.update(some)
    if not any(is_public(a) for a in some):
        raise LookupError("tailscale doesn't know the home's internet address yet")
    return frozenset(found)


async def look_up(host: str) -> list[str]:
    try:
        found = await asyncio.get_running_loop().getaddrinfo(host, None, family=socket.AF_INET, type=socket.SOCK_STREAM)
    except (OSError, UnicodeError):
        return []
    return [entry[4][0] for entry in found]


class WebGate:
    def __init__(self, resolve=look_up, own=own_addresses, connect=asyncio.open_connection):
        self._resolve, self._own_addresses, self._connect = resolve, own, connect
        self._own: frozenset[str] = frozenset()
        self._own_at = self._asked_at = float("-inf")
        self._own_lock = asyncio.Lock()
        self._open = 0

    async def serve(self, path: Path) -> asyncio.Server:
        return await asyncio.start_unix_server(self._client, path=str(path), limit=MAX_HEAD_BYTES)

    async def _known_own(self) -> frozenset[str]:
        async with self._own_lock:
            now = time.monotonic()
            if now - self._own_at > OWN_ADDRESSES_SECONDS and now - self._asked_at > ASK_AGAIN_SECONDS:
                self._asked_at = now
                try:
                    # Old ones are kept: forgetting would open them up.
                    self._own |= await asyncio.to_thread(self._own_addresses)
                    self._own_at = time.monotonic()
                except LookupError as exc:
                    log.warning("%s", exc)
            if time.monotonic() - self._own_at > OWN_ADDRESSES_STALE_SECONDS:
                raise Refused("No websites until this machine's own addresses are known")
            return self._own

    async def _reach(self, host: str, port: int):
        if host.lower().rstrip(".").endswith(TRACKERS):
            raise Refused(f"{host} only collects usage data")
        own = await self._known_own()
        addresses = await self._resolve(host)
        if not addresses:
            raise Refused(f"{host} wasn't found")
        for address in addresses:
            if not is_public(address, own):
                raise Refused(f"{host} is not a public address")
        try:
            return await asyncio.wait_for(self._connect(addresses[0], port), CONNECT_SECONDS)
        except (OSError, asyncio.TimeoutError):
            raise Unanswered(f"{host} didn't answer") from None

    async def _client(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        self._open += 1
        try:
            if self._open > MAX_CONNECTIONS:
                raise Refused("Too many connections")
            await self._handle(reader, writer)
        except Refused as exc:
            log.info("%s: %s", "no answer" if isinstance(exc, Unanswered) else "refused", exc)
            body = f"{exc}\n".encode("utf-8", "replace")
            writer.write(b"HTTP/1.1 %s\r\nContent-Type: text/plain; charset=utf-8\r\nConnection: close\r\n"
                         b"X-Friday-Gate: refused\r\nContent-Length: %d\r\n\r\n%s" % (exc.status, len(body), body))
        except (OSError, asyncio.IncompleteReadError, asyncio.LimitOverrunError, asyncio.TimeoutError):
            pass  # the box or the site hung up
        finally:
            self._open -= 1
            await _close(writer)

    async def _handle(self, reader, writer) -> None:
        head = await asyncio.wait_for(reader.readuntil(b"\r\n\r\n"), CONNECT_SECONDS)
        lines = head[:-4].decode("latin-1").split("\r\n")
        try:
            method, target, _ = lines[0].split(" ")
            parts = urlsplit(f"//{target}" if method == "CONNECT" else target)
            host, port = parts.hostname, parts.port
        except ValueError:
            raise Refused("That isn't a web request") from None
        if method == "CONNECT":
            if port != 443:
                raise Refused("Only secure web pages (port 443) can be reached this way")
            first = None
        elif method in ("GET", "HEAD") and parts.scheme == "http" and port in (None, 80):
            port, first = 80, self._plain(method, parts, lines[1:])
        else:
            raise Refused("Only reading web pages goes through without encryption")
        if not host:
            raise Refused("No site was named")
        site_reader, site_writer = await self._reach(host, port)
        log.info("%s:%d", host, port)
        try:
            if first is None:
                writer.write(b"HTTP/1.1 200 Connection established\r\n\r\n")
                await asyncio.gather(_copy(reader, site_writer), _copy(site_reader, writer))
            else:
                site_writer.write(first)
                await _copy(site_reader, writer)
        finally:
            await _close(site_writer)

    @staticmethod
    def _plain(method: str, parts, headers: list[str]) -> bytes:
        """One request, rebuilt, so nothing extra rides along on the connection."""
        path = (parts.path or "/") + (f"?{parts.query}" if parts.query else "")
        kept = [h for h in headers if h.partition(":")[0].strip().lower() not in
                ("host", "connection", "proxy-connection", "proxy-authorization", "content-length",
                 "transfer-encoding", "upgrade", "keep-alive", "te", "trailer")]
        return "\r\n".join([f"{method} {path} HTTP/1.1", f"Host: {parts.hostname}", *kept,
                            "Connection: close", "", ""]).encode("latin-1", "replace")


async def _copy(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
    while piece := await asyncio.wait_for(reader.read(65536), IDLE_SECONDS):
        writer.write(piece)
        await writer.drain()
    if writer.can_write_eof():
        writer.write_eof()


async def _close(writer: asyncio.StreamWriter) -> None:
    writer.close()
    try:
        await writer.wait_closed()
    except (OSError, asyncio.CancelledError):
        pass
