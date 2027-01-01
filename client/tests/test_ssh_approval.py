import subprocess
import sys
import threading
import time
import webbrowser

import pytest

from ssh_approval import Question, SshApproval, SshTry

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


class Answered:
    def __init__(self, pressed):
        self.pressed = lambda: pressed

    def stop(self):
        pass


def make(attempts, pressed=True, home=False, remote="100.64.0.9"):
    said, asked, opened = [], [], []
    approval = SshApproval(lambda: "mindForge.local", lambda: remote, said.append, attempt=attempts,
                           ask=lambda text: asked.append(text) or Answered(pressed), open_link=opened.append, reachable=lambda host: home)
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


def stand_in(code):
    commands = []

    def popen(command, **kw):
        commands.append(command)
        return subprocess.Popen([sys.executable, "-c", code], **kw)
    return popen, commands


@pytest.mark.parametrize("out, pressed", [("approve", True), ("", False)])
def test_the_notification(out, pressed):
    popen, commands = stand_in(f"print({out!r})")
    assert Question("Hello", popen).pressed() is pressed
    assert "--action=approve=Approve" in commands[0] and commands[0][-1] == "Hello"


def test_no_notification_program():
    def missing(*a, **kw):
        raise FileNotFoundError
    question = Question("Hello", missing)
    assert question.pressed() is False
    question.stop()


class Unanswered:
    """A notification nobody touches."""

    def __init__(self, text):
        self.gone = threading.Event()

    def pressed(self):
        self.gone.wait(10)
        return False

    def stop(self):
        self.gone.set()


def waiting(approval, name):
    """Runs check() on a thread until it waits at `name`."""
    thread = threading.Thread(target=approval.check, daemon=True)
    thread.start()
    deadline = time.monotonic() + 5
    while getattr(approval, name) is None and time.monotonic() < deadline:
        time.sleep(0.01)
    return thread


def test_the_menu_takes_over_from_an_unanswered_notification():
    approval, said, _, opened = make(Attempts("approve", "approve"))
    approval._ask = Unanswered
    thread = waiting(approval, "_question")
    approval._request()
    thread.join(5)
    assert opened == [LINK] and said == ["SSH to Mindforge is approved."] and not thread.is_alive()


def test_quitting_takes_the_notification_away():
    approval, said, _, opened = make(Attempts("approve"))
    approval._ask = lambda text: Question(text, stand_in("import time; time.sleep(30)")[0])
    thread = waiting(approval, "_question")
    process = approval._question._process
    approval.stop()
    thread.join(5)
    assert not thread.is_alive() and process.poll() is not None and said == opened == []


def test_quitting_ends_a_login_under_way():
    logins = []

    def attempt(address):
        logins.append(SshTry(address, pretend(WAITING, "time.sleep(30)")[0]))
        return logins[-1]
    approval, said, _, opened = make(attempt)
    thread = threading.Thread(target=approval._request, daemon=True)
    thread.start()
    deadline = time.monotonic() + 10
    while not opened and time.monotonic() < deadline:
        time.sleep(0.01)
    approval.stop()
    thread.join(5)
    assert opened == [LINK] and not thread.is_alive() and logins[0]._process.poll() is not None and said == []


def test_a_browser_that_does_not_open_is_said_at_once():
    def broken(link):
        raise webbrowser.Error("none")
    for open_link in (lambda link: False, broken):
        attempts = Attempts("approve")
        approval, said, _, _ = make(attempts)
        approval._open_link = open_link
        approval._request()
        assert len(said) == 1 and "browser didn't open" in said[0] and attempts.open == 0


def test_an_address_changed_meanwhile_is_the_one_approved():
    attempts, addresses = Attempts("approve", "approve"), ["old", "new"]
    approval, _, _, _ = make(attempts)
    approval._remote = lambda: addresses.pop(0)
    approval.check()
    assert attempts.addresses == ["old", "new"]


@pytest.mark.parametrize("name, act", [("_login", lambda a: a._look("a")), ("_login", lambda a: a._approve("a")), ("_question", lambda a: a._pressed("?"))])
def test_quitting_just_as_something_starts_still_finds_it(name, act):
    approval, said, _, _ = make(None)
    starting, go_on, stopped = threading.Event(), threading.Event(), threading.Event()

    class Started:
        link = None

        def answer(self, timeout):
            stopped.wait(5)
            return "failed"

        def pressed(self):
            return stopped.wait(5) and False

        def stop(self):
            stopped.set()

    def slowly(_):
        starting.set()
        go_on.wait(5)
        return Started()

    approval._attempt = approval._ask = slowly
    worker = threading.Thread(target=act, args=(approval,), daemon=True)
    worker.start()
    assert starting.wait(5)
    quitting = threading.Thread(target=approval.stop, daemon=True)
    quitting.start()
    quitting.join(0.1)
    assert quitting.is_alive()  # waits until it can see what started
    go_on.set()
    quitting.join(5)
    assert stopped.is_set() and not quitting.is_alive()
    worker.join(5)
    assert said == [] and getattr(approval, name) is None


def test_nothing_starts_once_friday_quits():
    attempts = Attempts()
    approval, said, asked, opened = make(attempts)
    approval.stop()
    approval.check()
    approval._request()
    assert attempts.addresses == asked == opened == said == []
