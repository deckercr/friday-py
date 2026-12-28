"""Tailscale asks for approval in the browser before it lets SSH through, and
again some hours later. While Mindforge is only reachable over Tailscale, this
checks whether that is due and, if so, says so once, with a button that opens
the page. Friday herself doesn't use SSH; the hourly backup copy does."""
import re
import signal
import socket
import subprocess
import threading
import webbrowser

import connection

SSH_HOST = "mindforge"   # the alias in ~/.ssh/config, which holds the user and key
CHECK_SECONDS = 900
FIRST_CHECK_SECONDS = 20  # let the start settle
ANSWER_SECONDS = 20       # for SSH to get in or show its link
APPROVE_SECONDS = 300     # for the user to finish in the browser
_LINK = re.compile(r"https://login\.tailscale\.com/a/[A-Za-z0-9]+(?=\s|$)")


class SshTry:
    """One SSH login. Either it gets in, or Tailscale prints a link and it waits."""

    def __init__(self, address: str, popen=subprocess.Popen):
        self.link = None
        self._settled = threading.Event()  # it ended, or it showed a link
        self._process = popen(
            ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=8", "-o", f"HostName={address}", "--", SSH_HOST, "true"],
            stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace")
        self._reader = threading.Thread(target=self._read, daemon=True, name="friday-ssh")
        self._reader.start()

    def _read(self) -> None:
        for line in self._process.stdout:
            found = _LINK.search(line)
            if found and self.link is None:
                self.link = found[0]
                self._settled.set()
        self._process.wait()
        self._settled.set()

    def answer(self, timeout: float) -> str:
        """"open" (SSH works), "approve" (there is a link) or "failed"."""
        self._settled.wait(timeout)
        if self._process.poll() == 0:
            return "open"
        return "approve" if self.link and self._process.poll() is None else "failed"

    def approved(self, timeout: float) -> bool:
        self._reader.join(timeout)
        return self._process.poll() == 0

    def stop(self) -> None:
        if self._process.poll() is None:
            self._process.terminate()
        self._reader.join(3)


class Question:
    """A notification with an Approve button that stays until it is answered."""

    def __init__(self, text: str, popen=subprocess.Popen):
        self._process = None
        try:
            self._process = popen(
                ["notify-send", "--app-name=Friday", "--icon=dialog-password", "--expire-time=0", "--action=approve=Approve",
                 "Friday", text], stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
        except OSError as exc:
            print(f"Could not ask for SSH approval ({exc!r})")

    def pressed(self) -> bool:
        """Waits for the answer. False when it was closed or stopped."""
        return self._process is not None and self._process.communicate()[0].strip() == "approve"

    def stop(self) -> None:
        if self._process is None or self._process.poll() is not None:
            return
        self._process.send_signal(signal.SIGINT)  # notify-send takes its notification away on this one
        try:
            self._process.wait(1)
        except subprocess.TimeoutExpired:
            self._process.kill()


def reachable(host: str, timeout: float = 3.0) -> bool:
    """Is Mindforge's own SSH there, on the home network?"""
    address = connection.resolve(host) if host else None
    if address is None:
        return False
    try:
        socket.create_connection((address, 22), timeout=timeout).close()
        return True
    except OSError:
        return False


class SshApproval:
    """`local()` and `remote()` give Mindforge's addresses, blank when unknown."""

    def __init__(self, local, remote, notify, ask=Question, attempt=SshTry, open_link=webbrowser.open, reachable=reachable):
        self._local, self._remote = local, remote
        self._notify, self._ask, self._attempt = notify, ask, attempt
        self._open_link, self._reachable = open_link, reachable
        self._busy = threading.Lock()
        self._ignored = False  # asked and not approved: not again until the menu, or a restart
        self._stopped = threading.Event()
        self._running_lock = threading.Lock()
        self._question = None  # the notification waiting for an answer
        self._login = None     # the SSH login under way

    def start(self) -> None:
        threading.Thread(target=self._loop, daemon=True, name="friday-ssh-approval").start()

    def stop(self) -> None:
        """Friday quits: take the notification away and end a login under way."""
        self._stopped.set()
        with self._running_lock:
            running = [thing for thing in (self._question, self._login) if thing is not None]
        for thing in running:
            thing.stop()

    def _loop(self) -> None:
        self._stopped.wait(FIRST_CHECK_SECONDS)
        while not self._stopped.is_set():
            try:
                self.check()
            except Exception as exc:  # noqa: BLE001 - only a convenience
                print(f"SSH approval check failed ({exc!r})")
            self._stopped.wait(CHECK_SECONDS)

    def check(self) -> None:
        """Ask for approval if it is due and SSH has to go over Tailscale."""
        if self._ignored or not self._busy.acquire(blocking=False):
            return
        try:
            if self._reachable(self._local()):
                return
            address = self._remote()
            if not address or self._look(address) != "approve":
                return
            # The address may have been changed while the question stood there.
            if self._pressed("Mindforge needs your approval for SSH.") and self._approve(self._remote() or address):
                return
            self._ignored = True
        finally:
            self._busy.release()

    def request(self) -> None:
        """Chosen in the menu: go straight to the page and always say how it went."""
        threading.Thread(target=self._request, daemon=True, name="friday-ssh-request").start()

    def _request(self) -> None:
        with self._running_lock:
            question = self._question
        if question is not None:
            question.stop()  # the menu answers it; what waited for it ends at once
        if not self._busy.acquire(timeout=5 if question is not None else 0):
            self._notify("SSH approval is already open. Look for its page in your browser.")
            return
        try:
            address = self._remote()
            if not address:
                self._notify("Mindforge's Tailscale address isn't known. Set it in Settings, under Connection.")
            else:
                self._approve(address)
        except Exception as exc:  # noqa: BLE001 - shown to the user
            self._notify(f"SSH approval failed: {exc}")
        finally:
            self._busy.release()

    def _begin(self, name: str, make):
        """Start something and remember it in one step, so stop() always finds
        it; None once Friday quits."""
        with self._running_lock:
            if self._stopped.is_set():
                return None
            thing = make()
            setattr(self, name, thing)
            return thing

    def _over(self, name: str) -> None:
        with self._running_lock:
            setattr(self, name, None)

    def _pressed(self, text: str) -> bool:
        question = self._begin("_question", lambda: self._ask(text))
        if question is None:
            return False
        try:
            return question.pressed() and not self._stopped.is_set()
        finally:
            self._over("_question")

    def _look(self, address: str) -> str:
        attempt = self._begin("_login", lambda: self._attempt(address))
        if attempt is None:
            return "stopped"
        try:
            return attempt.answer(ANSWER_SECONDS)
        finally:
            self._over("_login")
            attempt.stop()

    def _approve(self, address: str) -> bool:
        # A new login, so the link is fresh however long the question stood there.
        attempt = self._begin("_login", lambda: self._attempt(address))
        if attempt is None:
            return False
        try:
            answer = attempt.answer(ANSWER_SECONDS)
            if answer == "approve" and not self._stopped.is_set():
                if self._opened(attempt.link):
                    answer = "open" if attempt.approved(APPROVE_SECONDS) else "unfinished"
                else:
                    answer = "no browser"
        finally:
            self._over("_login")
            attempt.stop()
        if self._stopped.is_set():
            return False
        if answer == "open":
            self._ignored = False
        self._notify({"open": "SSH to Mindforge is approved.",
                      "unfinished": "SSH wasn't approved. To try again, choose Approve SSH in Friday's tray menu.",
                      "no browser": "Your browser didn't open, so SSH isn't approved. To try again, choose Approve SSH in Friday's tray menu.",
                      }.get(answer, "Mindforge didn't answer over SSH."))
        return answer == "open"

    def _opened(self, link: str) -> bool:
        try:
            return self._open_link(link) is not False
        except webbrowser.Error:
            return False
