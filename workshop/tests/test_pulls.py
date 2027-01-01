import json
import os
import shutil
import subprocess
from pathlib import Path

import httpx
import pytest

from gate import pulls
from gate.pulls import Places, main

OFFER = Path(__file__).parents[2] / "deploy/mindforge/workshop/offer.sh"
UP, FORK, BASE = "owner/code", "friday-bot/code", "main"
TOKEN = "ghp_" + "a1" * 20
ENV = {**os.environ, "GIT_CONFIG_GLOBAL": "/dev/null", "GIT_CONFIG_NOSYSTEM": "1", "GIT_AUTHOR_NAME": "x", "GIT_AUTHOR_EMAIL": "x@example.com",
       "GIT_COMMITTER_NAME": "x", "GIT_COMMITTER_EMAIL": "x@example.com"}


def git(where, *args):
    return subprocess.run(["git", *args], cwd=where, env=ENV, check=True, capture_output=True, text=True).stdout.strip()


class World:
    """GitHub as folders and a few answers, and a box with a copy of the code."""

    def __init__(self, tmp, monkeypatch):
        self.tmp, self.monkeypatch, self.hub, self.calls, self.open = tmp, monkeypatch, tmp / "hub", [], []
        self.login, self.scopes, self.push, self.forked = "friday-bot", "public_repo", False, False
        real = self.hub / f"{UP}.git"
        real.mkdir(parents=True)
        git(real, "init", "-q", "--bare", "-b", BASE)
        self.box = tmp / "box" / "friday-py"
        self.box.parent.mkdir()
        git(tmp, "clone", "-q", str(real), str(self.box))
        git(self.box, "checkout", "-q", "-b", BASE)
        self.write("app.py", "one\ntwo\n")
        self.write(".gitignore", "*.log\n")
        git(self.box, "add", "-A"), git(self.box, "commit", "-qm", "start"), git(self.box, "push", "-q", "origin", BASE)
        self.places = Places(repo=UP, base=BASE, git=str(self.hub), api="https://api.test", store=tmp / "store", token=tmp / "secret" / "token",
                             box=["env", f"HOME={tmp / 'box'}", f"TMPDIR={tmp}", str(OFFER)], transport=httpx.MockTransport(self.answer))
        pulls.write(self.places.token, TOKEN)

    def write(self, name, text):
        path = self.box / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)

    def answer(self, request):
        path, body = request.url.path, json.loads(request.content or b"{}")
        self.calls.append((request.method, path, body))
        assert request.headers["Authorization"] == f"Bearer {TOKEN}"
        if path == "/user":
            return httpx.Response(200, json={"login": self.login, "id": 7}, headers={"X-OAuth-Scopes": self.scopes})
        if path == f"/repos/{UP}":
            return httpx.Response(200, json={"permissions": {"push": self.push}})
        if path == f"/repos/{UP}/forks":
            if not self.forked:
                shutil.copytree(self.hub / f"{UP}.git", self.hub / f"{FORK}.git")
                self.forked = True
            return httpx.Response(202, json={"full_name": FORK})
        if path == f"/repos/{FORK}":
            return httpx.Response(200, json={"owner": {"login": "friday-bot"}, "parent": {"full_name": UP}})
        if path == f"/repos/{UP}/pulls" and request.method == "GET":
            return httpx.Response(200, json=[p for p in self.open if p["head"] == request.url.params["head"]])
        if path == f"/repos/{UP}/pulls":
            self.open.append({"number": 40 + len(self.open), "html_url": "https://github.test/pull/40", **body})
            return httpx.Response(201, json=self.open[-1])
        return httpx.Response(404)

    def ask(self, what, **asked):
        import io
        self.monkeypatch.setattr("sys.stdin", io.StringIO(json.dumps(asked)))
        return main(what, self.places)

    def look(self, title="Say the time once", summary="It said it twice."):
        return self.ask("look", title=title, summary=summary)

    def sent(self, what, branch="friday/say-the-time-once"):
        return git(self.hub / f"{FORK}.git", *what, branch)


@pytest.fixture
def world(tmp_path, monkeypatch):
    return World(tmp_path, monkeypatch)


def test_work_in_the_box_becomes_a_pull_request(world):
    world.write("app.py", "one\nthree\nfour\n")
    world.write("new/tests.py", "x = 1\n")
    world.write("noise.log", "never\n")
    before = git(world.box, "status", "--porcelain")
    seen = world.look()
    assert seen["ok"] and seen["fits"] and seen["branch"] == "friday/say-the-time-once" and seen["walls"] == []
    assert seen["files"] == [{"path": "app.py", "what": "changed", "added": 2, "removed": 1}, {"path": "new/tests.py", "what": "new", "added": 1, "removed": 0}]
    assert world.calls == []  # looking tells GitHub nothing
    assert git(world.box, "status", "--porcelain") == before and git(world.box, "for-each-ref", "refs/offer") == ""
    assert world.ask("open", offer=seen["offer"]) == {"ok": True, "number": 40, "url": "https://github.test/pull/40", "updated": False}
    assert world.open[0]["head"] == "friday-bot:friday/say-the-time-once" and world.open[0]["base"] == BASE
    assert world.sent(["show", "-s", "--format=%an %ae|%s"]) == "friday-bot 7+friday-bot@users.noreply.github.com|Say the time once"
    assert git(world.hub / f"{UP}.git", "branch", "--list") == f"* {BASE}"  # the real one is untouched
    assert not world.ask("open", offer=seen["offer"])["ok"]  # once


def test_her_own_commits_leave_their_history_behind(world):
    git(world.box, "checkout", "-q", "-b", "friday/clock")
    world.write("oops.txt", f"{TOKEN}\n")
    git(world.box, "add", "-A"), git(world.box, "commit", "-qm", "secret\n\nCo-authored-by: Someone <s@corp.com>")
    git(world.box, "rm", "-q", "oops.txt")
    world.write("app.py", "one\n")
    git(world.box, "add", "-A"), git(world.box, "commit", "-qm", "clean")
    seen = world.look()
    assert seen["branch"] == "friday/clock" and [f["path"] for f in seen["files"]] == ["app.py"]
    assert world.ask("open", offer=seen["offer"])["ok"]
    assert "Someone" not in world.sent(["log", "--format=%B%an"], "friday/clock") and world.sent(["rev-list", "--count"], "friday/clock") == "2"
    assert TOKEN not in subprocess.run(["git", "log", "-p", "friday/clock"], cwd=world.hub / f"{FORK}.git", capture_output=True, text=True).stdout


def test_more_work_is_added_to_the_open_one(world):
    world.write("app.py", "one\n")
    world.ask("open", offer=world.look()["offer"])
    seen = world.look()
    assert "already holds" in world.ask("open", offer=seen["offer"])["why"]
    world.write("app.py", "zero\n")
    again = world.ask("open", offer=world.look()["offer"])
    assert again["updated"] and again["number"] == 40 and len(world.open) == 1
    assert world.sent(["rev-list", "--count"]) == "3" and world.sent(["show", "-s", "--format=%P"]).count(" ") == 0


@pytest.mark.parametrize("name,text,why", [
    (".github/workflows/x.yml", "on: push\n", "not mine"), ("docs/x.md", "x\n", "not mine"), ("a/.env", "x\n", "not mine"), ("a/.gitattributes", "x\n", "not mine"),
    ("k.py", "T = '" + "ghp_" + "b2" * 20 + "'\n", "k.py, line 1, looks like it holds an access token"),
    ("k.py", "ok\n-----BEGIN RSA PRIVATE " + "KEY-----\n", "line 2, looks like it holds a private key"),
    ("k.py", "db_password = 'hunter2hunter2hunter2'\n", "a password"), ("k.py", "HOST = '100.101" + ".2.3'\n", "Tailscale"), ("k.py", "me@corp" + ".com\n", "email"),
    ("pic.bin", "a\0b", "isn't text"),
])
def test_what_may_never_be_sent(world, name, text, why):
    world.write(name, text)
    told = world.look()
    assert not told["ok"] and why in told["why"] and not (world.places.store / "offer.json").exists()


@pytest.mark.parametrize("domain", ["web.de", "corp.co", "corp.info", "mail.corp.xyz", "corp.co.uk", "corp.museum", "corp.xn--p1ai",
                                    "example.com.de", "noreply.github.com.de", "corp.service.de"])
def test_an_email_address_is_seen_whatever_it_ends_in(domain):
    with pytest.raises(pulls.Refused, match="an email address"):
        pulls.refuse_secrets(f"Ask <me@{domain}>.", "The text")


@pytest.mark.parametrize("text", ["x@example.com", "x@mail.example.org.", "7+x@users.noreply.github.com", "x@app.test", "user@1000.service", "backup@home.path", "backup@daily.target", "user@1000.slice", "me@box.local",
                                  "three@0.170.0", "@app.get", "a @ b.mean()", "postgres:test@localhost/x"])
def test_what_is_no_ones_address_is_fine(text):
    pulls.refuse_secrets(text, "The text")


def test_a_branch_name_is_looked_at_too(world):
    git(world.box, "checkout", "-q", "-b", "friday/ghp_" + "b2" * 20)
    world.write("app.py", "one\n")
    assert "branch name looks like it holds an access token" in world.look()["why"]


def test_a_huge_file_is_refused_unread(world, monkeypatch):
    world.write("big.txt", "x" * (pulls.MAX_BYTES + 1) + "\n")
    ran, real = [], pulls.Git.run
    monkeypatch.setattr(pulls.Git, "run", lambda self, *args, **kw: (ran.append(args), real(self, *args, **kw))[1])
    assert "too big" in world.look()["why"] and not any("-p" in a or "--numstat" in a for a in ran)


def test_removing_a_huge_file_is_refused_unread(world):
    world.write("big.txt", "x" * (pulls.MAX_BYTES + 1) + "\n")
    git(world.box, "add", "-A"), git(world.box, "commit", "-qm", "big"), git(world.box, "push", "-q", "origin", BASE)
    (world.box / "big.txt").unlink()
    assert "too big" in world.look()["why"]
    world.write("big.txt", "small\n")
    assert "too big" in world.look()["why"]


def test_what_only_looks_like_a_secret_is_fine(world):
    world.write("k.py", "password = os.environ['X']\nurl = 'postgresql://postgres:test@localhost/x'\nx@example.com\ntoken = 'ghp_...'\n@app.get\n")
    assert world.look()["ok"]


def test_links_are_not_followed_or_sent(world):
    (world.box / "link").symlink_to("/etc/passwd")
    assert "link" in world.look()["why"]


def test_changes_to_the_walls_are_pointed_out(world):
    world.write("deploy/mindforge/workshop/Containerfile", "x\n")
    assert world.look()["walls"] == ["deploy/mindforge/workshop/Containerfile"]


def test_nothing_changed_and_no_box(world):
    assert "Nothing has been changed" in world.look()["why"]
    world.places.box = ["false"]
    assert "box" in world.look()["why"]
    world.places.box = ["echo", "not a bundle"]
    assert "can't be read" in world.look()["why"]


def test_a_conflict_is_known_beforehand(world):
    other = world.tmp / "other"
    git(world.tmp, "clone", "-q", "-b", BASE, str(world.hub / f"{UP}.git"), str(other))
    (other / "app.py").write_text("ONE\ntwo\n")
    git(other, "commit", "-qam", "meanwhile"), git(other, "push", "-q")
    world.write("app.py", "1\ntwo\n")
    seen = world.look()
    assert seen["ok"] and not seen["fits"] and [f["path"] for f in seen["files"]] == ["app.py"]


@pytest.mark.parametrize("about,why", [
    ({"login": "Owner"}, "owner's account"), ({"scopes": "repo"}, "only public_repo"), ({"scopes": "public_repo, workflow"}, "only public_repo"),
    ({"scopes": ""}, "no scopes"), ({"push": True}, "collaborator"),
])
def test_a_token_that_can_do_too_much_is_not_used(world, about, why):
    world.write("app.py", "one\n")
    seen = world.look()
    for name, value in about.items():
        setattr(world, name, value)
    assert why in world.ask("open", offer=seen["offer"])["why"] and not world.forked and not world.open


def test_only_what_was_looked_at_lately_is_opened(world, monkeypatch):
    world.write("app.py", "one\n")
    first = world.look()
    world.write("app.py", "never looked at\n")
    assert not world.ask("open", offer="else")["ok"] and world.calls == []
    assert world.ask("open", offer=first["offer"])["ok"] and world.sent(["show"], "friday/say-the-time-once:app.py") == "one"
    seen = world.look()
    monkeypatch.setattr(pulls.time, "time", lambda now=pulls.time.time(): now + 1000)
    assert "looked at again" in world.ask("open", offer=seen["offer"])["why"]


def test_the_text_names_nobody_and_claims_no_one(world):
    world.write("app.py", "one\n")
    seen = world.look(title="Fix it\nnow", summary="Thanks @someone.\nCo-authored-by: X <x@example.com>\nDone.")
    world.ask("open", offer=seen["offer"])
    assert world.open[0]["title"] == "Fix it now" and "@someone" not in world.open[0]["body"] and "authored" not in world.open[0]["body"]
    assert not world.look(summary="")["ok"] and "email" in world.look(summary="ask me@corp" + ".com")["why"]


def test_saving_the_token(world, monkeypatch, capsys):
    world.places.token.unlink()
    world.write("app.py", "one\n")
    seen = world.look()
    assert seen["account"] is False and "no GitHub account" in world.ask("open", offer=seen["offer"])["why"]
    monkeypatch.setattr(pulls.getpass, "getpass", lambda _: "github_pat_x")
    assert not main("token", world.places)["ok"] and not world.places.token.exists()
    monkeypatch.setattr(pulls.getpass, "getpass", lambda _: TOKEN)
    assert main("token", world.places)["ok"] and world.places.token.read_text().strip() == TOKEN
    assert world.places.token.stat().st_mode & 0o777 == 0o600 and TOKEN not in capsys.readouterr().out


@pytest.mark.skipif("FRIDAY_PR_BASE" in os.environ, reason="another branch is asked for")
def test_her_work_starts_from_main_and_goes_there():
    assert Places().base == "main"
    assert '--branch "${FRIDAY_BRANCH:-main}"' in (OFFER.parent / "start-inside.sh").read_text()
