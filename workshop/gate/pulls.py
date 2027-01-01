"""The gatekeeper: turns the work in Friday's box into a pull request.

  python -m gate.pulls look    {"title", "summary"} on stdin: fetch the work, check it, say what it holds
  python -m gate.pulls open    {"offer"} on stdin: open the pull request that was looked at
  python -m gate.pulls token   ask for her GitHub token, check it and save it

It runs on the host, as a process of its own that ends with the job, so her
token is never in the gate that talks to the box. What the box hands over is
only read as data: one commit, whose files are checked here. Its messages,
authors and history are left behind; a new commit is made with the same files.
It goes to a fork of her own account, which can't write to the real repository,
so GitHub itself refuses her any push or merge there.
"""
import contextlib
import fcntl
import getpass
import json
import os
import re
import subprocess
import sys
import tempfile
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path

import httpx

MAX_BUNDLE = 20 * 1024 * 1024
MAX_FILES = 300
MAX_LINES = 20_000
MAX_BYTES = 4 * 1024 * 1024  # of all the changed files, unpacked, before and after
OFFER_SECONDS = 900
FORK_SECONDS = 40
TITLE_CHARS, SUMMARY_CHARS = 100, 4000
BRANCH = re.compile(r"friday/[a-z0-9][a-z0-9_-]{0,60}")
SCOPES = {"public_repo"}

# Never hers to change, or never to be published from this repository.
_BARRED = re.compile(r"(?:^|/)(?:\.github|\.claude|\.git[^/]*(?<!\.gitignore))(?:/|$)|^docs/|(?:^|/)(?:CLAUDE\.md|\.env[^/]*|id_[a-z0-9]+)$|\.(?:pem|key|p12|pfx|vrm)$",
                     re.IGNORECASE)
# Allowed, but the user should know: these keep her in her box and others out.
_WALLS = re.compile(r"^(?:workshop/gate/|deploy/|backend/app/(?:pairing|qwen)\.py|client/(?:pairing|page_proxy)\.py)")
_SECRETS = (
    ("a private key", re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY")),
    ("an access token", re.compile(r"\b(?:gh[pousr]_[A-Za-z0-9]{30,}|github_pat_\w{30,}|glpat-[\w-]{18,}|AKIA[0-9A-Z]{16}|xox[abprs]-[\w-]{10,}|"
                                   r"sk-[A-Za-z0-9_-]{20,}|tskey-[\w-]{10,}|hf_[A-Za-z0-9]{30,}|eyJ[\w-]{15,}\.eyJ[\w-]{15,}\.[\w-]{10,})")),
    ("a password or key", re.compile(r"(?i)\b\w*(?:password|passwd|secret|api_?key|access_?token|auth_?token)\w*[\"']?\s*[:=]\s*[\"'](?=[^\"']*\d)[^\"'\s{}<>$]{16,}[\"']")),
    ("a password in an address", re.compile(r"\b[a-z][a-z0-9+.-]*://[^/\s:@\"'{}<>$]+:(?!test@|postgres@|password@)[^/\s:@\"'{}<>$]+@", re.IGNORECASE)),
    ("a Tailscale address", re.compile(r"\b100\.(?:6[4-9]|[7-9]\d|1[01]\d|12[0-7])\.\d{1,3}\.\d{1,3}\b")),
    # Any ending counts, but for names no one can have mail at, GitHub's no-reply ones, and systemd's units (user@1000.service).
    ("an email address", re.compile(r"(?<![\w.+-])[\w.+-]+@(?!(?:[\w-]+\.)*(?:example\.(?:com|org|net)|noreply\.github\.com|[\w-]+\.(?:example|test|invalid|local|service|timer|socket|path|target|slice|scope|mount))(?![\w-]|\.\w))"
                                    r"(?:[\w-]+\.)+(?:[^\W\d_]{2,}|xn--[a-z0-9-]+)\b", re.IGNORECASE)),
)
_TRAILER = re.compile(r"^\s*(?:co-authored-by|signed-off-by|generated (?:with|by))\b.*$", re.IGNORECASE | re.MULTILINE)


class Refused(Exception):
    """Said to her as it is."""


@dataclass
class Places:
    repo: str = os.environ.get("FRIDAY_PR_REPO", "deckercr/friday-py")
    base: str = os.environ.get("FRIDAY_PR_BASE", "mindforge/remote-backend")
    git: str = "https://github.com"
    api: str = "https://api.github.com"
    store: Path = Path.home() / ".local/share/friday/pulls"
    token: Path = Path.home() / ".config/friday/github/token"
    box: list[str] = field(default_factory=lambda: ["podman", "exec", "friday-workshop", "/opt/friday/offer.sh"])
    transport: httpx.BaseTransport | None = None

    def url(self, repo: str) -> str:
        return f"{self.git}/{repo}.git"


class Git:
    """A bare repository of the gatekeeper's own. No one's settings, hooks or filters apply."""

    def __init__(self, folder: Path):
        self.folder = folder
        if not (folder / "HEAD").exists():
            folder.mkdir(parents=True, exist_ok=True)
            self("init", "-q", "--bare", ".")

    def run(self, *args: str, token: str = "", env: dict | None = None, words: str | None = None) -> subprocess.CompletedProcess:
        settings = ["-c", "core.hooksPath=/dev/null", "-c", "transfer.fsckObjects=true", "-c", "gc.auto=0",
                    # Kept packed and read in pieces: a small bundle can unpack to a huge file.
                    "-c", "fetch.unpackLimit=1", "-c", "core.bigFileThreshold=2m",
                    "-c", "http.followRedirects=false", "-c", "credential.helper="]
        if token:  # by way of the environment: a command line can be seen by others
            settings += ["-c", 'credential.helper=!f() { [ "$1" != get ] || printf "username=x-access-token\\npassword=%s\\n" "$FRIDAY_GITHUB_TOKEN"; }; f']
        own = {"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "HOME": str(self.folder), "LC_ALL": "C.UTF-8", "GIT_CONFIG_GLOBAL": "/dev/null",
               "GIT_CONFIG_NOSYSTEM": "1", "GIT_TERMINAL_PROMPT": "0", "GIT_ATTR_NOSYSTEM": "1", **(env or {})}
        if token:
            own["FRIDAY_GITHUB_TOKEN"] = token
        try:
            return subprocess.run(["git", *settings, *args], cwd=self.folder, env=own, capture_output=True, timeout=90,
                                  input=None if words is None else words.encode(), stdin=subprocess.DEVNULL if words is None else None)
        except subprocess.TimeoutExpired as exc:
            raise Refused("GitHub took too long to answer.") from exc

    def __call__(self, *args: str, why: str = "Git couldn't handle the change.", **about) -> str:
        done = self.run(*args, **about)
        if done.returncode != 0:
            print(f"git {args[0]}: {done.stderr.decode(errors='replace')[-600:]}", file=sys.stderr)
            raise Refused(why)
        return done.stdout.decode(errors="replace")


def from_box(command: list[str], base: str, into: Path) -> None:
    """The box's bundle, written to a file and no larger than allowed."""
    try:
        with into.open("wb") as file, subprocess.Popen([*command, base], stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                                                       stderr=subprocess.DEVNULL) as process:
            taken, deadline = 0, time.monotonic() + 60
            while piece := process.stdout.read1(65536):
                taken += len(piece)
                if taken > MAX_BUNDLE or time.monotonic() > deadline:
                    process.kill()
                    raise Refused("The change is too big to send.")
                file.write(piece)
            code = process.wait(timeout=30)
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise Refused("My box didn't answer.") from exc
    if code == 3:
        raise Refused("Nothing has been changed in my copy of the code.")
    if code != 0:
        raise Refused("My box isn't running, or my copy of the code isn't there.")


def changed(git: Git, base: str, tree: str) -> list[dict]:
    """The files that differ, checked. Refused with the reason if any may not be sent."""
    raw = git("diff-tree", "-r", "-z", "--raw", "--no-renames", base, tree).split("\0")
    files, blobs = [], []
    for about, path in zip(raw[0::2], raw[1::2]):
        _, mode, old, new, status = about.split()
        if not path.isprintable() or len(path) > 300:
            raise Refused("One of the file names can't be sent.")
        if _BARRED.search(path):
            raise Refused(f"{path} is not mine to change or publish. Take it out of the change first.")
        if mode not in ("100644", "100755", "000000"):
            raise Refused(f"{path} is a link or another repository, which I may not send.")
        blobs += [blob for blob in (old, new) if blob.strip("0")]  # both sides are in the patch
        files.append({"path": path, "what": {"A": "new", "D": "removed"}.get(status, "changed")})
    if not files:
        raise Refused("Nothing has been changed in my copy of the code.")
    if len(files) > MAX_FILES:
        raise Refused(f"The change touches {len(files)} files, which is too many for one pull request.")
    sizes = git("cat-file", "--batch-check=%(objectsize)", words="".join(f"{b}\n" for b in blobs)).split() if blobs else []
    if sum(map(int, sizes)) > MAX_BYTES:  # before any of it is read
        raise Refused("The change is too big for one pull request.")
    counts = git("diff-tree", "-r", "-z", "--numstat", "--no-renames", base, tree).split("\0")
    for file, count in zip(files, counts):
        added, removed, _ = count.split("\t", 2)
        if added == "-":
            raise Refused(f"{file['path']} isn't text, so nobody could review it.")
        file["added"], file["removed"] = int(added), int(removed)
    if sum(f["added"] + f["removed"] for f in files) > MAX_LINES:
        raise Refused("The change is too big for one pull request.")
    path, line = "", 0
    for text in git("diff-tree", "-r", "-p", "-a", "-U0", "--no-renames", "--no-color", "--no-ext-diff", "--no-textconv", base, tree).split("\n"):
        if text.startswith("diff --git "):
            path, line = text.rpartition(" b/")[2], 0
        elif text.startswith("@@"):
            line = int(re.search(r"\+(\d+)", text)[1])
        elif text.startswith("+") and line:
            refuse_secrets(text[1:], f"{path}, line {line},")
            line += 1
    for file in files:
        refuse_secrets(file["path"], "A file name")
    return files


def refuse_secrets(text: str, where: str) -> None:
    for kind, pattern in _SECRETS:
        if pattern.search(text):
            raise Refused(f"{where} looks like it holds {kind}, and the repository is public. Take it out first.")


def tidy(text, most: int) -> str:
    text = _TRAILER.sub("", str(text or "").replace("\r", ""))
    text = "".join(c for c in text if c == "\n" or c.isprintable())
    return text.replace("@", "@\u200b").strip()[:most].strip()  # names nobody by accident


def branch_for(told: str, title: str) -> str:
    refuse_secrets(told, "The branch name")
    if BRANCH.fullmatch(told) and told != "friday/unnamed":
        return told
    return "friday/" + (re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-")[:50].strip("-") or "change")


def look(places: Places, asked: dict) -> dict:
    title, summary = " ".join(tidy(asked.get("title"), TITLE_CHARS).split()), tidy(asked.get("summary"), SUMMARY_CHARS)
    if not title or not summary:
        raise Refused("It needs a title and a summary.")
    for text in (title, summary):
        refuse_secrets(text.replace("\u200b", ""), "The text")
    git = Git(places.store / "code.git")
    git("fetch", "-q", "--no-tags", places.url(places.repo), f"+refs/heads/{places.base}:refs/base", why="GitHub couldn't be reached.")
    with tempfile.TemporaryDirectory(dir=places.store) as folder:
        bundle = Path(folder) / "offer.bundle"
        from_box(places.box, places.base, bundle)
        why = "What my box handed over can't be read."
        heads = git("bundle", "list-heads", str(bundle), why=why).split()
        if len(heads) != 2 or not heads[1].startswith("refs/offer/"):
            raise Refused(why)
        git("fetch", "-q", "--no-tags", str(bundle), f"+{heads[1]}:refs/offered", why=why)
    from_ = git("merge-base", "refs/base", "refs/offered", why="The change doesn't start from the real code.").strip()
    tree = git("rev-parse", "refs/offered^{tree}").strip()
    files = changed(git, from_, tree)
    fits = git.run("merge-tree", "--write-tree", "refs/base", "refs/offered").returncode == 0
    offer = {"id": uuid.uuid4().hex, "at": time.time(), "from": from_, "tree": tree, "title": title, "summary": summary,
             "branch": branch_for(heads[1].removeprefix("refs/offer/"), title)}
    write(places.store / "offer.json", offer)
    return {"ok": True, "offer": offer["id"], "title": title, "branch": offer["branch"], "files": files, "fits": fits,
            "walls": [f["path"] for f in files if _WALLS.search(f["path"])], "account": places.token.exists()}


def write(path: Path, content) -> None:
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    new = path.with_suffix(".new")
    new.unlink(missing_ok=True)
    with os.fdopen(os.open(new, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w") as file:
        file.write(content if isinstance(content, str) else json.dumps(content))
    new.replace(path)


class GitHub:
    def __init__(self, places: Places, token: str):
        self._http = httpx.Client(base_url=places.api, timeout=20, transport=places.transport, headers={
            "Authorization": f"Bearer {token}", "Accept": "application/vnd.github+json", "X-GitHub-Api-Version": "2022-11-28",
            "User-Agent": "friday-gatekeeper"})

    def __call__(self, method: str, path: str, fine: tuple = (), **about) -> httpx.Response:
        try:
            answer = self._http.request(method, path, **about)
        except httpx.HTTPError as exc:
            raise Refused("GitHub couldn't be reached.") from exc
        if answer.status_code == 401:
            raise Refused("GitHub doesn't accept my token any more. It may have expired; a new one is needed.")
        if answer.is_error and answer.status_code not in fine:
            print(f"github {method} {path}: {answer.status_code} {answer.text[:600]}", file=sys.stderr)
            raise Refused(f"GitHub said no ({answer.status_code}).")
        return answer


def who(places: Places, github: GitHub) -> dict:
    """Her account, if the token is hers and can do no more than it must."""
    answer = github("GET", "/user")
    scopes = {s.strip() for s in answer.headers.get("X-OAuth-Scopes", "").split(",") if s.strip()}
    me = answer.json()
    if me["login"].lower() == places.repo.partition("/")[0].lower():
        raise Refused("That token belongs to the owner's account. It must come from my own.")
    if scopes != SCOPES:
        raise Refused(f"The token must be a classic one with only public_repo ticked; this one has {', '.join(sorted(scopes)) or 'no scopes'}.")
    if (github("GET", f"/repos/{places.repo}").json().get("permissions") or {}).get("push"):
        raise Refused("My account can write to the real repository. Remove it as a collaborator first.")
    return me


def open_pull(places: Places, asked: dict) -> dict:
    try:
        offer = json.loads((places.store / "offer.json").read_text())
    except (OSError, ValueError):
        offer = {}
    if not offer or offer["id"] != asked.get("offer") or time.time() - offer["at"] > OFFER_SECONDS:
        raise Refused("That change has to be looked at again first.")
    try:
        token = places.token.read_text().strip()
    except OSError as exc:
        raise Refused("I have no GitHub account set up yet.") from exc
    github = GitHub(places, token)
    me = who(places, github)
    fork = github("POST", f"/repos/{places.repo}/forks", json={"default_branch_only": True}).json()["full_name"]
    deadline = time.monotonic() + FORK_SECONDS
    while (found := github("GET", f"/repos/{fork}", fine=(404,))).status_code == 404:
        if time.monotonic() > deadline:
            raise Refused("GitHub is still making my copy of the repository. Try again in a minute.")
        time.sleep(2)
    if found.json()["owner"]["login"] != me["login"] or (found.json().get("parent") or {}).get("full_name") != places.repo:
        raise Refused("My copy on GitHub isn't a fork of the real repository.")

    git, branch = Git(places.store / "code.git"), offer["branch"]
    pulls = github("GET", f"/repos/{places.repo}/pulls",
                   params={"head": f"{me['login']}:{branch}", "state": "open", "base": places.base}).json()
    parents, force = [offer["from"]], "+"
    if pulls:  # more work on one that is open: added on top, so the user sees what is new
        git("fetch", "-q", "--no-tags", places.url(fork), f"+refs/heads/{branch}:refs/before", why="My copy on GitHub couldn't be read.")
        before = git("rev-parse", "refs/before").strip()
        if git("rev-parse", "refs/before^{tree}").strip() == offer["tree"]:
            raise Refused(f"Pull request {pulls[0]['number']} already holds exactly this.")
        known = git.run("merge-base", "--is-ancestor", offer["from"], before).returncode == 0
        parents, force = [before] if known else [before, offer["from"]], ""
    name = {f"GIT_{who_}_{what}": value for who_ in ("AUTHOR", "COMMITTER")
            for what, value in (("NAME", me["login"]), ("EMAIL", f"{me['id']}+{me['login']}@users.noreply.github.com"))}
    commit = git("commit-tree", offer["tree"], *(x for p in parents for x in ("-p", p)), env=name,
                 words=f"{offer['title']}\n\n{offer['summary']}\n").strip()
    git("push", "-q", places.url(fork), f"{force}{commit}:refs/heads/{branch}", token=token, why="GitHub didn't take the change.")
    if not pulls:
        pulls = [github("POST", f"/repos/{places.repo}/pulls", json={
            "title": offer["title"], "body": offer["summary"], "head": f"{me['login']}:{branch}", "base": places.base,
            "maintainer_can_modify": True}).json()]
        updated = False
    else:
        updated = True
    with contextlib.suppress(OSError):
        (places.store / "offer.json").unlink()
    return {"ok": True, "number": pulls[0]["number"], "url": pulls[0]["html_url"], "updated": updated}


def save_token(places: Places) -> None:
    token = getpass.getpass("Friday's GitHub token (it stays hidden): ").strip()
    if not re.fullmatch(r"ghp_[A-Za-z0-9]{30,}", token):
        raise Refused("That isn't a classic GitHub token: those start with ghp_. Nothing was saved.")
    me = who(places, GitHub(places, token))
    write(places.token, token + "\n")
    places.token.parent.chmod(0o700)
    print(f"Saved. Friday can now open pull requests as {me['login']}.")


def main(what: str, places: Places | None = None) -> dict:
    places = places or Places()
    try:
        if what == "token":
            save_token(places)
            return {"ok": True}
        asked = json.loads(sys.stdin.read() or "{}")
        places.store.mkdir(parents=True, exist_ok=True, mode=0o700)
        with (places.store / "lock").open("w") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            return {"look": look, "open": open_pull}[what](places, asked)
    except Refused as exc:
        return {"ok": False, "why": str(exc)}
    except (ValueError, KeyError, OSError, subprocess.SubprocessError) as exc:
        print(f"{what}: {exc!r}", file=sys.stderr)
        return {"ok": False, "why": "Something went wrong with the pull request, so nothing more was done."}


if __name__ == "__main__":
    told = main(sys.argv[1] if len(sys.argv) > 1 else "look")
    if sys.argv[1:] == ["token"]:
        if not told["ok"]:
            sys.exit(told["why"])
    else:
        print(json.dumps(told))
