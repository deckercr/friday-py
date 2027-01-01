"""This laptop's pairing with Mindforge: its own key, and the certificate that
proves a machine is Mindforge. Made by pair.py."""
import json
import os
import socket
import ssl
from dataclasses import asdict, dataclass, field
from pathlib import Path

from tls_socket import ThreadSafeSSLSocket

PAIRING_PATH = Path(os.environ.get("FRIDAY_PAIRING_PATH", "~/.config/friday/pairing.json")).expanduser()
SERVER_NAME = "friday-mindforge"  # the name in Mindforge's certificate


@dataclass(frozen=True)
class Pairing:
    device: str
    key: str = field(repr=False)
    certificate: str = field(repr=False)

    @property
    def headers(self) -> dict:
        return {"Authorization": f"Bearer {self.key}"}

    def context(self) -> ssl.SSLContext:
        """Trusts Mindforge's certificate and nothing else, whatever address it is at."""
        context = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)  # checks the certificate and the name
        context.load_verify_locations(cadata=self.certificate)
        context.sslsocket_class = ThreadSafeSSLSocket
        return context

    def secure(self, sock: socket.socket, timeout: float) -> ThreadSafeSSLSocket:
        """Encrypt a connected socket. ssl.SSLError when the other end isn't Mindforge."""
        try:
            sock.settimeout(timeout)
            secured = self.context().wrap_socket(sock, server_hostname=SERVER_NAME)
        except BaseException:
            sock.close()
            raise
        secured.settimeout(None)
        secured.share()
        return secured


def parse(text: str) -> Pairing:
    """The pairing in `text` (JSON). ValueError if it isn't a whole one."""
    data = json.loads(text)
    if not isinstance(data, dict):
        raise ValueError("not a pairing")
    values = [data.get(name) for name in ("device", "key", "certificate")]
    if not all(isinstance(value, str) and value for value in values):
        raise ValueError("the pairing is incomplete")
    pairing = Pairing(*values)
    if not pairing.key.isascii() or not pairing.key.isprintable():
        raise ValueError("the pairing's key is damaged")
    try:
        pairing.context()
    except ssl.SSLError as exc:
        raise ValueError(f"the pairing's certificate is damaged ({exc})") from None
    return pairing


def load(path: Path | None = None) -> Pairing | None:
    """This laptop's pairing, or None when it isn't paired (or the file is damaged)."""
    try:
        return parse(Path(path or PAIRING_PATH).read_text())
    except (OSError, ValueError):
        return None


def save(pairing: Pairing, path: Path | None = None) -> None:
    path = Path(path or PAIRING_PATH)
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".partial")
    partial.unlink(missing_ok=True)
    with os.fdopen(os.open(partial, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w") as f:
        json.dump(asdict(pairing), f)
    os.replace(partial, path)
