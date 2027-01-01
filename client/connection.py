"""Where Friday's backend is: a local and a remote (Tailscale) address, saved
on this laptop, and which of them to use."""
import http.client
import ipaddress
import json
import os
import queue
import re
import socket
import threading
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from urllib.parse import urlsplit

import pairing

SETTINGS_PATH = Path.home() / ".config" / "friday" / "connection.json"
PORT = 8000
MODES = ("auto", "local", "remote")
SIDES = ("local", "remote")
LABELS = {"local": "Local", "remote": "Remote (Tailscale)"}
PROBE_TIMEOUT_SECONDS = 3.0
LOOKUP_TIMEOUT_SECONDS = 3.0  # away from home the system takes ~8 s to give up on mindForge.local
CHECK_SECONDS = 10.0   # between automatic checks
RETRY_SECONDS = 0.5    # between tries of a switch that waits for her to be idle
_NAME = re.compile(r"(?=.{1,253}$)[A-Za-z0-9](?:[A-Za-z0-9-]*[A-Za-z0-9])?(?:\.[A-Za-z0-9](?:[A-Za-z0-9-]*[A-Za-z0-9])?)*")


@dataclass(frozen=True)
class ConnectionSettings:
    mode: str = "auto"
    local: str = "mindForge.local"
    remote: str = ""
    last: str = "local"  # the side last used: where automatic mode starts


def clean_host(text) -> str:
    """The IPv4 address or name in `text`, which may be a pasted link. Blank
    stays blank (no address). ValueError, worded for the user, otherwise."""
    if not isinstance(text, str):
        raise ValueError("That isn't an address")
    text = text.strip()
    if not text:
        return ""
    problem = ValueError(f"\"{text[:60]}\" isn't an IP address or a name")
    try:
        parts = urlsplit(text if "://" in text else "//" + text)
        host, _ = parts.hostname or "", parts.port
    except ValueError:
        raise problem from None
    if ":" in host or text.count(":") > 2:
        raise ValueError("Use the IPv4 address (like 100.64.0.1), not the IPv6 one")
    if re.fullmatch(r"[0-9.]+", host):
        try:
            return str(ipaddress.IPv4Address(host))
        except ValueError:
            raise problem from None
    if not _NAME.fullmatch(host):
        raise problem
    # urlsplit lowercases the name; keep it as typed.
    at = text.lower().find(host)
    return text[at:at + len(host)]


def server_url(host: str) -> str:
    return f"wss://{host}:{PORT}/ws/session"


def load_settings(path: Path) -> ConnectionSettings:
    """The saved settings; anything missing or damaged falls back to its default."""
    settings = ConnectionSettings()
    try:
        data = json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return settings
    if not isinstance(data, dict):
        return settings
    if data.get("mode") in MODES:
        settings = replace(settings, mode=data["mode"])
    if data.get("last") in SIDES:
        settings = replace(settings, last=data["last"])
    for side in SIDES:
        try:
            settings = replace(settings, **{side: clean_host(data[side])})
        except (KeyError, ValueError):
            pass
    return settings


def save_settings(path: Path, settings: ConnectionSettings) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".partial")
    partial.write_text(json.dumps(asdict(settings), indent=2) + "\n")
    os.replace(partial, path)


def resolve(host: str, timeout: float = LOOKUP_TIMEOUT_SECONDS) -> str | None:
    """The host's IPv4 address, or None when it isn't found in time. The
    system's lookup can't be cut short, so a slow one is left to a thread."""
    try:
        return str(ipaddress.IPv4Address(host))
    except ValueError:
        pass
    answer = queue.Queue()

    def look():
        try:
            answer.put(socket.getaddrinfo(host, None, socket.AF_INET, socket.SOCK_STREAM)[0][4][0])
        except (OSError, UnicodeError):
            answer.put(None)

    threading.Thread(target=look, daemon=True, name="friday-lookup").start()
    try:
        return answer.get(timeout=timeout)
    except queue.Empty:
        return None


def probe(host: str, timeout: float = PROBE_TIMEOUT_SECONDS, port: int = PORT) -> bool:
    """True when Mindforge answers at `host` and lets this laptop in. The
    certificate is checked before the key is sent, so nothing else can pass
    for it or learn the key."""
    paired = pairing.load() if host else None
    if paired is None:
        return False
    address = resolve(host)
    if address is None:
        return False
    connection = http.client.HTTPConnection(address, port, timeout=timeout)
    try:
        connection.sock = paired.secure(socket.create_connection((address, port), timeout=timeout), timeout)
        connection.sock.settimeout(timeout)
        connection.request("GET", "/api/status", headers=paired.headers)
        response = connection.getresponse()
        status = json.loads(response.read(65536)) if response.status == 200 else None
        return isinstance(status, dict) and {"gpu", "ram", "cpu"} <= status.keys()
    except (OSError, ValueError, http.client.HTTPException):
        return False
    finally:
        connection.close()


def renew_key(host: str, port: int = PORT) -> None:
    """Replace this laptop's key. Mindforge keeps the old one valid until the
    new one is used, so stopping halfway is harmless. ValueError or OSError if it fails."""
    paired = pairing.load()
    if paired is None:
        raise ValueError("This laptop isn't paired")
    address = resolve(host)
    if address is None:
        raise ValueError(f"{host} wasn't found on the network")
    connection = http.client.HTTPConnection(address, port)
    try:
        connection.sock = paired.secure(
            socket.create_connection((address, port), timeout=PROBE_TIMEOUT_SECONDS), PROBE_TIMEOUT_SECONDS)
        connection.sock.settimeout(PROBE_TIMEOUT_SECONDS)
        connection.request("POST", "/api/devices/new-key", headers=paired.headers)
        response = connection.getresponse()
        text = response.read(65536)
        if response.status != 200:
            raise ValueError(f"Mindforge refused ({response.status})")
        key = json.loads(text).get("key")
    except (http.client.HTTPException, AttributeError) as exc:
        raise ValueError(f"Mindforge's answer made no sense ({exc})") from None
    finally:
        connection.close()
    new = replace(paired, key=key)
    pairing.parse(json.dumps(asdict(new)))  # whole and usable, or ValueError before anything is replaced
    pairing.save(new)
    if probe(host, port=port):  # its first use retires the old key
        return
    pairing.save(paired)
    if probe(host, port=port):
        raise ValueError("Mindforge couldn't switch to the new key, so this laptop keeps its old one")
    pairing.save(new)  # nothing answers: the new key may already count
    raise ValueError("The new key is saved, but Mindforge didn't answer to it yet")


class ConnectionManager:
    """Keeps the saved addresses and moves Friday between them.

    Looking up and trying an address can take seconds, so requests only queue
    here and one worker thread does them in order.

    apply(url, quiet) moves the app over and returns False while she is busy;
    `quiet` asks it to leave an open conversation alone too. can_move(quiet)
    tells whether apply would go ahead now.
    """

    def __init__(self, path, apply, publish, can_move=lambda quiet: True, notify=lambda text: None, probe=probe, finders=None,
                 check_seconds: float = CHECK_SECONDS):
        self._path = path
        self._apply = apply
        self._publish = publish
        self._can_move = can_move
        self._notify = notify
        self._probe = probe
        self._finders = finders or {}
        self._check_seconds = check_seconds
        self._settings = load_settings(path)
        side = self._settings.last if self._settings.mode == "auto" else self._settings.mode
        if not self._address(side):
            other = "remote" if side == "local" else "local"
            side = other if self._address(other) else side
        self._side = side
        # Both blank: the usual name, so the tray can start and be put right.
        self._host = self._address(side) or ConnectionSettings.local
        self._pending = None      # (side, host, quiet) waiting for her to be idle
        self._undo_mode = None    # the mode to go back to if a chosen side stops answering while it waits
        self._candidate = None    # what the last automatic check wanted, if not where she is
        self._sure = True         # act on one check: at the start and after a failed turn
        self._answering = None    # did an address answer the last check? None: not checked
        self._error = ""
        self._jobs = queue.Queue()
        self._thread = None

    def _address(self, side: str) -> str:
        return getattr(self._settings, side)

    @property
    def url(self) -> str:
        return server_url(self._host)

    @property
    def mode(self) -> str:
        return self._settings.mode

    def address(self, side: str) -> str:
        """The saved address for "local" or "remote"; may be blank."""
        return self._address(side)

    # -- requests, from any thread

    def set_mode(self, mode) -> None:
        if isinstance(mode, str) and mode in MODES:
            self._jobs.put(lambda: self._do_set_mode(mode))

    def save_addresses(self, local, remote, request=None) -> None:
        """`request` comes back in the server_saved event, so a page knows its own save."""
        self._jobs.put(lambda: self._do_save(local, remote, request))

    def find(self, which) -> None:
        if isinstance(which, str) and which in self._finders:
            self._jobs.put(lambda: self._do_find(which))

    def recheck(self) -> None:
        """A turn could not reach the backend: look again now."""
        self._jobs.put(self._do_recheck)

    # -- the worker

    def start(self) -> None:
        self._thread = threading.Thread(target=self._run, daemon=True, name="friday-connection")
        self._thread.start()

    def stop(self) -> None:
        self._jobs.put(None)
        if self._thread is not None:
            self._thread.join(timeout=3)

    def _run(self) -> None:
        self._guard(self.check)
        while True:
            try:
                job = self._jobs.get(timeout=RETRY_SECONDS if self._pending else self._check_seconds)
            except queue.Empty:
                job = self.retry if self._pending else self.check
            if job is None:
                return
            self._guard(job)

    def run_waiting(self) -> None:
        """Do the queued requests on this thread (tests)."""
        while not self._jobs.empty():
            self._guard(self._jobs.get())

    def _guard(self, job) -> None:
        try:
            job()
        except Exception as exc:  # noqa: BLE001 - the worker must keep going
            print(f"Connection check failed ({exc!r})")

    def check(self) -> None:
        """Automatic mode: local if it answers, else remote. A change needs
        the same answer twice in a row, so one Wi-Fi hiccup moves nothing."""
        if self._settings.mode != "auto":
            self._answering = self._probe(self._host)
            self._report()
            return
        side = next((s for s in SIDES if self._address(s) and self._probe(self._address(s))), None)
        if side is None:
            side = self._find_new_address()
        self._answering = side is not None
        wanted = (side, self._address(side)) if side else None
        if wanted is None or wanted == (self._side, self._host):
            self._candidate = self._pending = None
            if wanted:
                self._sure, self._error = False, ""
        elif self._sure or wanted == self._candidate:
            self._candidate, self._sure = None, False
            # Leave an open conversation alone only if it can still go on.
            self._switch(*wanted, quiet=self._probe(self._host))
            return
        else:
            self._candidate = wanted
        self._report()

    def _find_new_address(self) -> str | None:
        """No saved address answers: try Mindforge's usual name, then ask
        Tailscale for its current address. The side it saved a new address
        for, or None. This can't wait for the Find button, because the
        Settings page comes from Mindforge too."""
        usual = ConnectionSettings.local
        if self._settings.local != usual and self._probe(usual):
            return "local" if self._store(replace(self._settings, local=usual)) else None
        try:
            hosts = self._finders["remote"]()
        except (KeyError, ValueError, OSError):
            return None
        host = next((h for h in hosts if h != self._settings.remote and self._probe(h)), None)
        if host is not None and self._store(replace(self._settings, remote=host)):
            return "remote"
        return None

    def retry(self) -> None:
        if not self._pending or not self._can_move(self._pending[2]):
            return
        side, host, quiet = self._pending
        if self._probe(host):  # it may have gone while the switch waited
            self._switch(side, host, quiet)
            return
        self._pending = None
        if quiet:
            self._report()  # an automatic switch: the next check decides again
            return
        undo, self._undo_mode = self._undo_mode, None
        if undo is not None and not self._store(replace(self._settings, mode=undo)):
            return
        self._fail(f"{LABELS[side]} ({host}) stopped answering; still using {self._host}")

    def _do_recheck(self) -> None:
        self._sure = True
        self.check()

    def _do_set_mode(self, mode: str) -> None:
        self._error = ""
        if mode != "auto":
            host = self._address(mode)
            if not host:
                self._fail(f"No {LABELS[mode]} address is saved yet")
                return
            if not self._probe(host):
                self._fail(f"{LABELS[mode]} ({host}) isn't answering, so nothing was changed")
                return
        before = self._undo_mode or self._settings.mode
        if not self._store(replace(self._settings, mode=mode)):
            return
        self._candidate = self._pending = None
        self._undo_mode = before if mode != "auto" else None
        if mode == "auto":
            self._do_recheck()
        else:
            self._answering = True
            self._switch(mode, host, quiet=False)

    def _do_save(self, local, remote, request) -> None:
        self._error = ""
        try:
            local, remote = clean_host(local), clean_host(remote)
        except ValueError as exc:
            self._error = str(exc)
            self._report()
            return
        if not self._store(replace(self._settings, local=local, remote=remote)):
            return
        self._publish({"type": "server_saved", "local": local, "remote": remote, "request": request})
        if self._pending and self._address(self._pending[0]) != self._pending[1]:
            self._pending = self._undo_mode = None  # it waited for an address that has been replaced
        self._candidate = None
        mode = self._settings.mode
        if mode == "auto":
            self._do_recheck()
            return
        host = self._address(mode)
        if host == self._host and self._side == mode:
            self._pending = None
        elif host and self._probe(host):
            self._answering = True
            self._switch(mode, host, quiet=False)
            return
        else:
            self._error = (f"Saved, but {host} isn't answering; still using {self._host}" if host
                           else f"Saved, but {LABELS[mode]} is chosen and has no address")
        self._report()

    def _do_find(self, which: str) -> None:
        def say(state, hosts=(), detail=""):
            self._publish({"type": "server_found", "which": which, "state": state, "hosts": list(hosts), "detail": detail})

        say("searching")
        try:
            hosts = self._finders[which]()
        except Exception as exc:  # noqa: BLE001 - shown beside the button
            say("error", detail=str(exc) or type(exc).__name__)
            return
        say("done", hosts, "" if hosts else "Mindforge wasn't found on this network")

    # -- moving and telling

    def _switch(self, side: str, host: str, quiet: bool) -> None:
        if host == self._host:
            moved = False  # the same place under the other name: nothing to reconnect
        elif self._apply(server_url(host), quiet):
            moved = True
        else:
            self._pending = (side, host, quiet)
            self._report()
            return
        self._pending = self._undo_mode = None
        self._side, self._host, self._error = side, host, ""
        if self._settings.last != side:
            self._store(replace(self._settings, last=side))
        if moved:
            print(f"Connection: now {LABELS[side]} ({host})")
            self._notify(f"Now connected through {LABELS[side]}")
        self._report()

    def _store(self, settings: ConnectionSettings) -> bool:
        try:
            save_settings(self._path, settings)
        except OSError as exc:
            self._error = f"Couldn't save the connection settings ({exc})"
            self._report()
            return False
        self._settings = settings
        return True

    def _fail(self, text: str) -> None:
        self._error = text
        self._notify(text)
        self._report()

    def _report(self) -> None:
        self._publish({"type": "server", "mode": self._settings.mode, "local": self._settings.local,
                       "remote": self._settings.remote, "via": self._side, "current": self._host,
                       "answering": self._answering, "waiting": self._pending is not None, "error": self._error})
