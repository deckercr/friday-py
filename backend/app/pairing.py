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
from datetime import date
from pathlib import Path

PAIRING_DIR = Path(os.environ.get("FRIDAY_PAIRING_DIR", "~/.config/friday/pairing")).expanduser()
SERVER_NAME = "friday-mindforge"  # the name in the certificate; the client checks it
CERT_DAYS = 20 * 365
_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,63}")


def _digest(key: str) -> str:
    return hashlib.sha256(key.encode()).hexdigest()


def _write_private(path: Path, text: str) -> None:
    partial = path.with_name(path.name + ".partial")
    partial.unlink(missing_ok=True)
    with os.fdopen(os.open(partial, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w") as f:
        f.write(text)
    os.replace(partial, path)


class Pairing:
    def __init__(self, folder: Path = PAIRING_DIR):
        self.folder = Path(folder)
        self.cert = self.folder / "cert.pem"
        self.key = self.folder / "key.pem"
        self._devices = self.folder / "devices.json"
        self._read_as = None  # the file's state when _digests was read
        self._digests: list[str] = []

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
            devices[name] = {"key_sha256": _digest(key), "added": date.today().isoformat()}
            _write_private(self._devices, json.dumps(devices, indent=2) + "\n")
            return {"device": name, "key": key, "certificate": self.cert.read_text()}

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

    def allows(self, authorization: str) -> bool:
        """Whether an Authorization header carries a paired device's key.
        Reads the file again when it changes, so a removal counts at once."""
        scheme, _, key = authorization.partition(" ")
        if scheme.lower() != "bearer" or not key:
            return False
        try:
            stat = self._devices.stat()
            state = (stat.st_mtime_ns, stat.st_ino, stat.st_size)
            if state != self._read_as:
                self._digests = [d["key_sha256"] for d in self._load().values()]
                self._read_as = state
        except (OSError, ValueError):
            self._digests, self._read_as = [], None  # damaged: nobody, rather than anybody
        digest = _digest(key.strip())
        return any([hmac.compare_digest(digest.encode(), known.encode()) for known in self._digests])


class RequireKey:
    """ASGI wrapper: nothing behind it is reached without a paired device's key."""

    def __init__(self, app, pairing: Pairing):
        self._app = app
        self._pairing = pairing

    async def __call__(self, scope, receive, send) -> None:
        if scope["type"] == "lifespan" or self._pairing.allows(self._header(scope)):
            await self._app(scope, receive, send)
        elif scope["type"] == "websocket":
            await receive()
            await send({"type": "websocket.close", "code": 1008})  # before accepting: the client gets a 403
        else:
            body = b'{"detail":"This device is not paired with Friday"}'
            await send({"type": "http.response.start", "status": 401, "headers": [
                (b"content-type", b"application/json"), (b"content-length", str(len(body)).encode()),
                (b"www-authenticate", b"Bearer")]})
            await send({"type": "http.response.body", "body": body})

    @staticmethod
    def _header(scope) -> str:
        values = [value for name, value in scope.get("headers", []) if name == b"authorization"]
        return values[0].decode("latin-1") if len(values) == 1 else ""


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
            print(f"{args.name} can no longer connect. To cut a connection it has open: "
                  "systemctl --user restart friday-backend")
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
