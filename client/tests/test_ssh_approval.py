import subprocess
import sys

import pytest

import ssh_approval
from ssh_approval import SshApproval, SshTry

LINK = "https://login.tailscale.com/a/g12ab"
WAITING = f"# Tailscale SSH requires an additional check.\n# To authenticate, visit: {LINK}\n"


def pretend(text, then):
    """An ssh that prints `text` and then runs `then`."""
    commands = []

    def popen(command, **kw):
        commands.append(command)
        return subprocess.Popen([sys.executable, "-c", f"import sys, time; print({text!r}, end='', flush=True); {then}"], **kw)
    return popen, commands


def test_a_login_that_gets_in():
    popen, commands = pretend("", "pass")
    attempt = SshTry("100.64.0.9", popen)
    assert attempt.answer(10) == "open" and attempt.link is None
    assert commands[0][0] == "ssh" and "HostName=100.64.0.9" in commands[0] and commands[0][-3:] == ["--", "mindforge", "true"]


def test_a_login_that_waits_for_approval_and_then_gets_in():
    attempt = SshTry("a", pretend(WAITING, "time.sleep(0.5)")[0])
    assert attempt.answer(10) == "approve" and attempt.link == LINK
    assert attempt.approved(10)


def test_a_login_nobody_approves():
    attempt = SshTry("a", pretend(WAITING, "time.sleep(30)")[0])
    assert attempt.answer(10) == "approve" and not attempt.approved(0.1)
    attempt.stop()
    assert attempt._process.poll() is not None


@pytest.mark.parametrize("text", [
    "Permission denied\n", "visit: https://login.tailscale.com.evil.example/a/g12\n", "visit: http://login.tailscale.com/a/g12\n",
    "visit: https://login.tailscale.com/a/../logout\n", "visit: https://evil.example/https://login.tailscale.com/b/g12\n"])
def test_only_tailscales_own_links_count(text):
    attempt = SshTry("a", pretend(text, "sys.exit(255)")[0])
    assert attempt.answer(10) == "failed" and attempt.link is None


class Attempts:
    """Hands out logins that end as told; "approve" becomes `then` once the page is open."""

    def __init__(self, *answers, then=True):
        self.answers, self.then, self.open, self.addresses = list(answers), then, 0, []

    def __call__(self, address):
        self.addresses.append(address)
        self.open += 1
        outer, answer = self, self.answers.pop(0)

        class One:
            link = LINK

            def answer(self, timeout):
                return answer

            def approved(self, timeout):
                return outer.then

            def stop(self):
                outer.open -= 1
        return One()


def make(attempts, pressed=True, home=False, remote="100.64.0.9"):
    said, asked, opened = [], [], []
    approval = SshApproval(lambda: "mindForge.local", lambda: remote, said.append, attempt=attempts,
                           ask=lambda text: asked.append(text) or pressed, open_link=opened.append, reachable=lambda host: home)
    return approval, said, asked, opened


def test_the_button_opens_a_fresh_link_and_says_when_it_worked():
    attempts = Attempts("approve", "approve", "approve", "approve")
    approval, said, asked, opened = make(attempts)
    approval.check()
    assert opened == [LINK] and said == ["SSH to Mindforge is approved."] and attempts.open == 0
    approval.check()  # due again some hours later
    assert len(asked) == 2


@pytest.mark.parametrize("home, remote, answers", [(True, "100.64.0.9", []), (False, "", []), (False, "a", ["open"]), (False, "a", ["failed"])])
def test_nothing_is_asked_when_there_is_no_need(home, remote, answers):
    attempts = Attempts(*answers)
    approval, said, asked, opened = make(attempts, home=home, remote=remote)
    approval.check()
    assert said == asked == opened == [] and attempts.answers == [] and attempts.open == 0


def test_ignoring_it_is_respected_until_the_menu():
    attempts = Attempts("approve", "approve", "approve")
    approval, said, asked, opened = make(attempts, pressed=False)
    approval.check()
    approval.check()
    assert len(asked) == 1 and opened == [] and len(attempts.addresses) == 1
    approval._request()
    assert opened == [LINK] and said == ["SSH to Mindforge is approved."]
    approval.check()
    assert len(asked) == 2


def test_a_page_that_is_never_finished():
    approval, said, asked, opened = make(Attempts("approve", "approve", then=False))
    approval.check()
    approval.check()
    assert len(asked) == 1 and "wasn't approved" in said[0]


def test_the_menu_always_answers():
    approval, said, asked, _ = make(Attempts("open", "failed"))
    approval._request()
    approval._request()
    approval._busy.acquire()
    approval._request()
    assert said[0] == "SSH to Mindforge is approved." and "didn't answer" in said[1] and "already open" in said[2] and asked == []
    approval, said, _, _ = make(Attempts(), remote="")
    approval._request()
    assert "isn't known" in said[0]


@pytest.mark.parametrize("out, pressed", [("approve\n", True), ("", False)])
def test_the_notification(out, pressed):
    commands = []
    assert ssh_approval.ask("Hello", run=lambda c, **kw: commands.append(c) or subprocess.CompletedProcess(c, 0, out)) is pressed
    assert "--action=approve=Approve" in commands[0] and commands[0][-1] == "Hello"


def test_no_notification_program():
    def missing(*a, **kw):
        raise FileNotFoundError
    assert ssh_approval.ask("Hello", run=missing) is False
