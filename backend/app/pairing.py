"""Who may use Friday: each paired device has its own key, and Mindforge has a
certificate those devices check.

On Mindforge, in backend/:  uv run python -m app.pairing add NAME | remove NAME | list
"""
import argparse
import contextlib
import fcntl
import hashlib
import hmac
import json
import os
import re
import secrets
import subprocess
import sys
import threading
import time
from collections import Counter, deque
from datetime import date
from pathlib import Path
from typing import NamedTuple

from fastapi import APIRouter, HTTPException, Request

PAIRING_DIR = Path(os.environ.get("FRIDAY_PAIRING_DIR", "~/.config/friday/pairing")).expanduser()
SERVER_NAME = "friday-mindforge"  # the name in the certificate; the client checks it
CERT_DAYS = 20 * 365
_SAVE_ACTIVITY_SECONDS = 30
_REFUSED_KEPT = 200
_DAY = 24 * 3600
_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,63}")


def _digest(key: str) -> str:
    return hashlib.sha256(key.encode()).hexdigest()


def _write_private(path: Path, text: str) -> None:
    partial = path.with_name(path.name + ".partial")
    partial.unlink(missing_ok=True)
    with os.fdopen(os.open(partial, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w") as f:
        f.write(text)
    os.replace(partial, path)


class Device(NamedTuple):
    """One pairing: pairing a name again makes another one."""
    name: str
    id: str


class Pairing:
    def __init__(self, folder: Path = PAIRING_DIR):
        self.folder = Path(folder)
        self.cert = self.folder / "cert.pem"
        self.key = self.folder / "key.pem"
        self._devices = self.folder / "devices.json"
        self._read_as = None  # the file's state when _keys was read
        self._keys: dict[str, Device] = {}  # a key's hash -> its device
        self._new: set[str] = set()  # hashes of new keys not used yet
        self.activity = Activity(self.folder / "activity.json")

    @property
    def closed(self) -> bool:
        """Once anything has been paired, only paired devices get in. Any one
        of the files counts, so losing another never opens the door."""
        return any(path.exists() for path in (self.cert, self.key, self._devices))

    def _load(self) -> dict:
        """The devices by name. ValueError or OSError if the file is damaged or unreadable."""
        try:
            devices = json.loads(self._devices.read_text())
        except FileNotFoundError:
            return {}
        if not isinstance(devices, dict) or not all(
                isinstance(d, dict) and isinstance(d.get("key_sha256"), str) for d in devices.values()):
            raise ValueError(f"{self._devices} is damaged")
        return devices

    def names(self) -> list[tuple[str, str]]:
        return [(name, d.get("added", "")) for name, d in sorted(self._load().items())]

    @contextlib.contextmanager
    def _changing(self):
        """One change at a time, across processes: a change that read the list
        before another one wrote it would bring a removed key back."""
        self.folder.mkdir(parents=True, exist_ok=True)
        self.folder.chmod(0o700)
        with open(self.folder / ".lock", "w") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            yield

    def add(self, name: str) -> dict:
        """Pair `name` (again: its old key stops working). The key is only ever shown here."""
        if not _NAME.fullmatch(name):
            raise ValueError("a device name is letters, digits, dots, dashes and underscores")
        with self._changing():
            devices = self._load()
            if not (self.cert.exists() and self.key.exists()):
                self._make_certificate()
            key = secrets.token_urlsafe(32)
            devices[name] = {"id": secrets.token_hex(8), "key_sha256": _digest(key), "added": date.today().isoformat()}
            _write_private(self._devices, json.dumps(devices, indent=2) + "\n")
            return {"device": name, "key": key, "certificate": self.cert.read_text()}

    def new_key(self, device: Device) -> str:
        """Another key for a paired device. The old one works until the new
        one is first used, so losing the answer locks nobody out."""
        with self._changing():
            devices = self._load()
            entry = devices.get(device.name)
            if entry is None or entry.get("id", "") != device.id:
                raise ValueError(f"{device.name} was removed or paired again")
            key = secrets.token_urlsafe(32)
            entry["next_sha256"] = _digest(key)
            _write_private(self._devices, json.dumps(devices, indent=2) + "\n")
            return key

    def _start_using(self, digest: str) -> None:
        """The first use of a new key: the old one stops working. OSError or
        ValueError if that can't be saved."""
        with self._changing():
            devices = self._load()
            for device in devices.values():
                if device.get("next_sha256") == digest:
                    device["key_sha256"] = device.pop("next_sha256")
                    device["added"] = date.today().isoformat()
                    _write_private(self._devices, json.dumps(devices, indent=2) + "\n")
                    return

    def remove(self, name: str) -> bool:
        with self._changing():
            devices = self._load()
            if devices.pop(name, None) is None:
                return False
            _write_private(self._devices, json.dumps(devices, indent=2) + "\n")
            return True

    def _make_certificate(self) -> None:
        old_umask = os.umask(0o077)
        try:
            subprocess.run(
                ["openssl", "req", "-x509", "-newkey", "ec", "-pkeyopt", "ec_paramgen_curve:prime256v1", "-nodes",
                 "-days", str(CERT_DAYS), "-subj", f"/CN={SERVER_NAME}",
                 "-addext", f"subjectAltName=DNS:{SERVER_NAME}", "-keyout", str(self.key), "-out", str(self.cert)],
                check=True, capture_output=True, text=True, timeout=30)
        finally:
            os.umask(old_umask)

    def _refresh(self) -> None:
        """Read the devices again if the file changed, so a removal counts at once."""
        try:
            stat = self._devices.stat()
            state = (stat.st_mtime_ns, stat.st_ino, stat.st_size)
            if state == self._read_as:
                return
            keys, new = {}, set()
            for name, device in self._load().items():
                keys[device["key_sha256"]] = paired = Device(name, str(device.get("id", "")))
                if isinstance(device.get("next_sha256"), str):
                    keys[device["next_sha256"]] = paired
                    new.add(device["next_sha256"])
            self._keys, self._new, self._read_as = keys, new, state
        except (OSError, ValueError):
            self._keys, self._new, self._read_as = {}, set(), None  # damaged: nobody, rather than anybody

    def who(self, authorization: str) -> Device | None:
        """The paired device whose key an Authorization header carries, if any."""
        scheme, _, key = authorization.partition(" ")
        if scheme.lower() != "bearer" or not key:
            return None
        self._refresh()
        digest = _digest(key.strip())
        matches = [device for known, device in self._keys.items() if hmac.compare_digest(digest.encode(), known.encode())]
        if not matches:
            return None
        if digest in self._new:
            try:
                self._start_using(digest)
            except (OSError, ValueError) as exc:
                # Letting it in would say the old key is dead when it isn't.
                print(f"Could not retire an old key, so the new one is refused ({exc})", flush=True)
                return None
            self._refresh()
            return self._keys.get(digest)  # None: removed in the meantime
        return matches[0]

    def allows(self, authorization: str) -> bool:
        return self.who(authorization) is not None

    def still_paired(self, device: "Device") -> bool:
        """Whether a connection this device opened may go on: a new key keeps
        it, removing the device ends it even if the name is paired again."""
        self._refresh()
        return device in self._keys.values()


class Activity:
    """When each device was last here, and who was refused. A record for the
    Settings page: losing or failing to save it changes nobody's access."""

    def __init__(self, path: Path, clock=time.time):
        self._path = path
        self._clock = clock
        self._lock = threading.Lock()
        self._saved_at = 0.0
        self.connections = Counter()  # open voice connections by device
        self.last_seen: dict[str, float] = {}
        self._refused: deque = deque(maxlen=_REFUSED_KEPT)  # (time, address, path)
        try:
            data = json.loads(path.read_text())
            self.last_seen = {str(k): float(v) for k, v in data["last_seen"].items()}
            self._refused.extend((float(t), str(a), str(p)) for t, a, p in data["refused"])
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            pass

    def seen(self, name: str) -> None:
        self.last_seen[name] = self._clock()
        self._save()

    def refuse(self, address: str, path: str) -> None:
        self._refused.append((self._clock(), address, path[:80]))
        self._save()

    def refused(self) -> list[dict]:
        """The last day's refusals by address, newest first."""
        since = self._clock() - _DAY
        found: dict[str, dict] = {}
        for when, address, path in list(self._refused):
            if when >= since:
                entry = found.setdefault(address, {"address": address, "count": 0})
                entry.update(count=entry["count"] + 1, last=when, path=path)
        return sorted(found.values(), key=lambda e: -e["last"])

    def _save(self) -> None:
        with self._lock:
            now = self._clock()
            if now - self._saved_at < _SAVE_ACTIVITY_SECONDS:
                return
            self._saved_at = now
            try:
                _write_private(self._path, json.dumps({"last_seen": dict(self.last_seen), "refused": list(self._refused)}))
            except OSError:
                pass


class RequireKey:
    """ASGI wrapper: nothing behind it is reached without a paired device's key."""

    def __init__(self, app, pairing: Pairing):
        self._app = app
        self._pairing = pairing

    async def __call__(self, scope, receive, send) -> None:
        if scope["type"] == "lifespan":
            await self._app(scope, receive, send)
            return
        activity = self._pairing.activity
        device = self._pairing.who(self._header(scope))
        if device is None:
            activity.refuse((scope.get("client") or ("unknown",))[0], scope.get("path", ""))
            await self._refuse(scope, receive, send)
            return
        name = device.name
        activity.seen(name)
        scope = {**scope, "friday_device": device}
        if scope["type"] != "websocket":
            await self._app(scope, receive, send)
            return

        async def receive_while_paired():
            message = await receive()
            if message["type"] == "websocket.receive" and not self._pairing.still_paired(device):
                await send({"type": "websocket.close", "code": 1008})  # removed since it connected
                return {"type": "websocket.disconnect", "code": 1008}
            return message

        activity.connections[name] += 1
        try:
            await self._app(scope, receive_while_paired, send)
        finally:
            activity.connections[name] -= 1
            activity.seen(name)

    @staticmethod
    async def _refuse(scope, receive, send) -> None:
        if scope["type"] == "websocket":
            await receive()
            await send({"type": "websocket.close", "code": 1008})  # before accepting: the client gets a 403
            return
        body = b'{"detail":"This device is not paired with Friday"}'
        await send({"type": "http.response.start", "status": 401, "headers": [
            (b"content-type", b"application/json"), (b"content-length", str(len(body)).encode()),
            (b"www-authenticate", b"Bearer")]})
        await send({"type": "http.response.body", "body": body})

    @staticmethod
    def _header(scope) -> str:
        values = [value for name, value in scope.get("headers", []) if name == b"authorization"]
        return values[0].decode("latin-1") if len(values) == 1 else ""


def devices_router(pairing: Pairing) -> APIRouter:
    """The paired devices, for the Settings page. Keys are only ever hashes here,
    except a new one, which goes to the device it is for."""
    router = APIRouter()

    def own(request: Request) -> Device | None:
        return request.scope.get("friday_device")

    def is_own(request: Request, name: str) -> bool:
        device = own(request)
        return device is not None and device.name == name

    @router.get("/api/devices")
    def devices(request: Request) -> dict:
        activity = pairing.activity
        try:
            names = pairing.names()
        except (OSError, ValueError):
            raise HTTPException(500, "The list of devices can't be read")
        return {"devices": [{"name": name, "added": added, "last_seen": activity.last_seen.get(name),
                             "connected": activity.connections[name] > 0, "this": is_own(request, name)}
                            for name, added in names],
                "refused": activity.refused()}

    @router.post("/api/devices/new-key")
    def new_key(request: Request) -> dict:
        device = own(request)
        if device is None:
            raise HTTPException(409, "Only a paired device can ask for a new key")
        try:
            return {"key": pairing.new_key(device)}
        except (OSError, ValueError) as exc:
            raise HTTPException(500, f"Couldn't make a new key ({exc})")

    @router.post("/api/devices/{name}/remove")
    def remove(name: str, request: Request) -> dict:
        if is_own(request, name):
            raise HTTPException(409, "That is the device you are using; give it a new key instead")
        try:
            removed = pairing.remove(name)
        except (OSError, ValueError) as exc:
            raise HTTPException(500, f"Couldn't remove it ({exc})")
        if not removed:
            raise HTTPException(404, "No such device")
        return {"ok": True}

    return router


def main(argv=None, pairing: Pairing | None = None) -> int:
    pairing = pairing or Pairing()
    parser = argparse.ArgumentParser(prog="python -m app.pairing", description="Which devices may use Friday")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("add", help="pair a device and print its key once").add_argument("name")
    commands.add_parser("remove", help="stop a device from connecting").add_argument("name")
    commands.add_parser("list", help="the paired devices")
    args = parser.parse_args(argv)
    try:
        if args.command == "add":
            print(json.dumps(pairing.add(args.name)))
        elif args.command == "remove":
            if not pairing.remove(args.name):
                print(f"No device called {args.name} is paired", file=sys.stderr)
                return 1
            print(f"{args.name} can no longer connect")
        else:
            for name, added in pairing.names():
                print(f"{name}  (paired {added})")
    except subprocess.CalledProcessError as exc:
        print(f"openssl could not make the certificate: {exc.stderr.strip()}", file=sys.stderr)
        return 1
    except (OSError, ValueError) as exc:
        print(exc, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
