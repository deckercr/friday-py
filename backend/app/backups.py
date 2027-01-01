"""Back up Friday's database, schedule backups, and restore a dump, for the window."""
import json
import os
import re
import subprocess
import tempfile
import threading
from datetime import datetime
from pathlib import Path

import psycopg
from fastapi import APIRouter
from fastapi.responses import JSONResponse

BACKUP_TIMEOUT = 300
SAFETY_LABEL = "before-restore"
DEFAULT_TIME = "03:30"
DEFAULT_KEEP = 14
MIN_KEEP, MAX_KEEP = 3, 60
DUMP_NAME = re.compile(r"^friday-([0-9]{8})-([0-9]{6})(-[a-z-]+)?\.dump$")
TIME_FORMAT = re.compile(r"^([01]\d|2[0-3]):[0-5]\d$")
ON_CALENDAR = re.compile(r"^OnCalendar=\*-\*-\* (\d\d:\d\d)\s*$", re.M)
BUSY = "a backup or restore is already running"


def default_backup_dir() -> Path:
    return Path(os.environ.get("BACKUP_DIR") or Path.home() / "backups" / "friday")


def _dump_time(name: str) -> datetime:
    """The timestamp in a dump's name is Mindforge local time (an hour repeated by DST resolves arbitrarily)."""
    match = DUMP_NAME.match(name)
    return datetime.strptime(match.group(1) + match.group(2), "%Y%m%d%H%M%S").astimezone()


class Backups:
    def __init__(self, backup_dir, database_url, repo_dir, unit_dir, env_path, status_path,
                 run=subprocess.run, connect=psycopg.connect, clock=lambda: datetime.now().astimezone()):
        self._dir = Path(backup_dir)
        self._database_url = database_url
        self._repo_dir = Path(repo_dir)
        self._unit_dir = Path(unit_dir)
        self._env_path = Path(env_path)
        self._status_path = Path(status_path)
        self._run = run
        self._connect = connect
        self._clock = clock
        self._lock = threading.Lock()

    # ---- reading ----

    def _systemctl(self, *args, timeout=30):
        try:
            return self._run(["systemctl", "--user", *args], capture_output=True, text=True, timeout=timeout)
        except Exception as error:
            return subprocess.CompletedProcess(args, 1, "", str(error))

    def _dumps(self) -> list[dict]:
        if not self._dir.is_dir():
            return []
        dumps = []
        for path in self._dir.iterdir():
            if DUMP_NAME.match(path.name) and path.is_file():
                dumps.append({"name": path.name, "time": _dump_time(path.name).isoformat(),
                              "size": path.stat().st_size})
        dumps.sort(key=lambda d: d["name"], reverse=True)
        return dumps

    def _schedule_time(self) -> str:
        try:
            found = ON_CALENDAR.findall((self._unit_dir / "friday-backup.timer.d" / "schedule.conf").read_text())
        except OSError:
            return DEFAULT_TIME
        return found[-1] if found else DEFAULT_TIME

    def _keep(self) -> int:
        try:
            for line in self._env_path.read_text().splitlines():
                key, _, value = line.partition("=")
                if key.strip() == "KEEP" and value.strip().isdigit():
                    return int(value.strip())
        except OSError:
            pass
        return DEFAULT_KEEP

    def _next_run(self):
        done = self._systemctl("show", "friday-backup.timer", "-p", "NextElapseUSecRealtime", "--value")
        text = (done.stdout or "").strip()
        if done.returncode != 0 or not text:
            return None
        try:
            return datetime.strptime(" ".join(text.split()[:3]), "%a %Y-%m-%d %H:%M:%S").astimezone().isoformat()
        except ValueError:
            return None

    def _active(self, *units) -> bool:
        """True when systemd says any of the units is active or activating."""
        done = self._systemctl("is-active", *units)
        return any(line.strip() in ("active", "activating") for line in (done.stdout or "").splitlines())

    def _raw_status(self):
        try:
            status = json.loads(self._status_path.read_text())
        except (OSError, ValueError):
            return None
        return status if isinstance(status, dict) else None

    def _restore_active(self) -> bool:
        """A restore is running only while the status file says so and systemd agrees."""
        status = self._raw_status()
        return bool(status and status.get("state") == "running"
                    and self._active("friday-restore.service", "friday-restore.timer"))

    def _backup_active(self) -> bool:
        return self._active("friday-backup.service")

    def last_restore(self):
        status = self._raw_status()
        if status and status.get("state") == "running" and not self._lock.locked() and not self._restore_active():
            return {**status, "state": "failed", "message": "restore stopped without finishing"}
        return status

    def _folder(self) -> str:
        try:
            return "~/" + self._dir.relative_to(Path.home()).as_posix()
        except ValueError:
            return str(self._dir)

    def summary(self) -> dict:
        dumps = self._dumps()
        enabled = self._systemctl("is-enabled", "friday-backup.timer").returncode == 0
        return {
            "folder": self._folder(),
            "dumps": dumps,
            "count": len(dumps),
            "total_size": sum(d["size"] for d in dumps),
            "schedule": {"enabled": enabled, "time": self._schedule_time(),
                         "next_run": self._next_run() if enabled else None},
            "keep": self._keep(),
            "running": self._lock.locked() or self._backup_active() or self._restore_active(),
            "last_restore": self.last_restore(),
        }

    # ---- actions ----

    def run_backup(self) -> tuple[bool, str]:
        if not self._lock.acquire(blocking=False):
            return False, BUSY
        try:
            if self._restore_active() or self._backup_active():
                return False, BUSY
            done = self._systemctl("start", "friday-backup.service", timeout=BACKUP_TIMEOUT)
            if done.returncode != 0:
                return False, (done.stderr or "").strip() or f"backup failed (exit {done.returncode})"
            return True, "backup finished"
        finally:
            self._lock.release()

    def save_schedule(self, enabled: bool, time: str, keep: int) -> dict:
        if not isinstance(time, str) or not TIME_FORMAT.match(time):
            raise ValueError("time must be 24-hour HH:MM")
        if isinstance(keep, bool) or not isinstance(keep, int) or not MIN_KEEP <= keep <= MAX_KEEP:
            raise ValueError(f"keep must be a whole number from {MIN_KEEP} to {MAX_KEEP}")
        if not isinstance(enabled, bool):
            raise ValueError("enabled must be true or false")
        dropin = self._unit_dir / "friday-backup.timer.d" / "schedule.conf"
        previous = {path: self._read_or_none(path) for path in (dropin, self._env_path)}
        try:
            dropin.parent.mkdir(parents=True, exist_ok=True)
            self._write(dropin, f"[Timer]\nOnCalendar=\nOnCalendar=*-*-* {time}\n")
            kept = [l for l in (previous[self._env_path] or "").splitlines()
                    if l.partition("=")[0].strip() != "KEEP"]
            self._env_path.parent.mkdir(parents=True, exist_ok=True)
            self._write(self._env_path, "\n".join([*kept, f"KEEP={keep}"]) + "\n")
        except OSError as error:
            self._put_back(previous)
            raise RuntimeError(f"could not save the schedule: {error}") from error
        # The timer is a symlink from the repo, and `disable` removes linked units, so
        # enabling goes by absolute path (this also re-creates the link).
        timer = str(self._repo_dir / "deploy" / "mindforge" / "friday-backup.timer")
        turn = ("enable", "--now", timer) if enabled else ("disable", "--now", "friday-backup.timer")
        for args in (("daemon-reload",), turn):
            done = self._systemctl(*args)
            if done.returncode != 0:
                self._put_back(previous)
                self._systemctl("daemon-reload")
                raise RuntimeError((done.stderr or "").strip() or f"systemctl {args[0]} failed")
        return self.summary()

    @staticmethod
    def _read_or_none(path: Path):
        try:
            return path.read_text()
        except OSError:
            return None

    def _put_back(self, previous: dict) -> None:
        for path, text in previous.items():
            try:
                if text is None:
                    path.unlink(missing_ok=True)
                else:
                    self._write(path, text)
            except OSError:
                pass

    @staticmethod
    def _write(path: Path, text: str) -> None:
        fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=path.name + ".")
        try:
            with os.fdopen(fd, "w") as handle:
                handle.write(text)
            os.replace(tmp, path)
        except BaseException:
            Path(tmp).unlink(missing_ok=True)
            raise

    def _checked(self, name: str) -> Path:
        if not isinstance(name, str) or not DUMP_NAME.match(name) or not (self._dir / name).is_file():
            raise LookupError("no such backup")
        return self._dir / name

    def compare(self, name: str) -> dict:
        self._checked(name)
        if not self._database_url:
            raise RuntimeError("the database is off")
        since = _dump_time(name)
        try:
            conn = self._connect(self._database_url, connect_timeout=3)
            try:
                messages, newest = conn.execute(
                    "select count(*), max(created_at) from messages where forgotten_at is null").fetchone()
                facts = conn.execute("select count(*) from memories where replaced_by is null").fetchone()[0]
                new_messages = conn.execute(
                    "select count(*) from messages where forgotten_at is null and created_at > %s", (since,)
                ).fetchone()[0]
                new_facts = conn.execute(
                    "select count(*) from memories where replaced_by is null and updated_at > %s", (since,)
                ).fetchone()[0]
            finally:
                conn.close()
        except Exception as error:
            raise RuntimeError(f"could not read the database: {error}") from error
        return {"dump": name, "dump_time": since.isoformat(),
                "now": {"messages": messages, "facts": facts,
                        "newest_message": newest.astimezone().isoformat() if newest else None},
                "since": {"messages": new_messages, "facts": new_facts}}

    def _write_status(self, state: str, dump: str, message: str) -> None:
        self._status_path.parent.mkdir(parents=True, exist_ok=True)
        self._write(self._status_path, json.dumps(
            {"state": state, "dump": dump, "message": message, "at": self._clock().isoformat()}))

    def restore(self, name: str) -> tuple[bool, str, str | None]:
        dump = self._checked(name)
        if not self._lock.acquire(blocking=False):
            return False, BUSY, None
        safety = None
        try:
            if self._restore_active() or self._backup_active():
                return False, BUSY, None
            before = {d["name"] for d in self._dumps()}
            env = {**os.environ, "BACKUP_DIR": str(self._dir), "BACKUP_LABEL": SAFETY_LABEL}
            try:
                done = self._run([str(self._repo_dir / "deploy" / "mindforge" / "backup.sh")], env=env,
                                 capture_output=True, text=True, timeout=BACKUP_TIMEOUT)
            except Exception as error:
                return False, f"safety backup failed, nothing was restored: {error}", None
            if done.returncode != 0:
                detail = (done.stderr or "").strip() or f"exit {done.returncode}"
                return False, f"safety backup failed, nothing was restored: {detail}", None
            fresh = sorted((d["name"] for d in self._dumps()
                            if d["name"] not in before and d["name"].endswith(f"-{SAFETY_LABEL}.dump")), reverse=True)
            safety = fresh[0] if fresh else None
            self._write_status("running", name, "starting")
            self._systemctl("stop", "friday-restore.timer")
            self._systemctl("reset-failed", "friday-restore.service", "friday-restore.timer")
            started = self._run(
                ["systemd-run", "--user", "--unit=friday-restore", "--on-active=2s", "--timer-property=AccuracySec=100ms",
                 f"--setenv=FRIDAY_RESTORE_STATUS={self._status_path}",
                 str(self._repo_dir / "deploy" / "mindforge" / "restore.sh"), str(dump)],
                capture_output=True, text=True, timeout=30)
            if started.returncode != 0:
                detail = (started.stderr or "").strip() or f"exit {started.returncode}"
                self._write_status("failed", name, f"could not start the restore: {detail}")
                return False, f"could not start the restore: {detail}", safety
            return True, "restore starting", safety
        except Exception as error:
            status = self._raw_status()
            if status and status.get("state") == "running":
                try:
                    self._write_status("failed", name, f"could not start the restore: {error}")
                except OSError:
                    pass
            return False, f"restore failed to start: {error}", safety
        finally:
            self._lock.release()


def backups_router(backups: Backups) -> APIRouter:
    router = APIRouter()

    def error(message: str, code: int):
        return JSONResponse({"ok": False, "message": message}, status_code=code)

    @router.get("/api/backups")
    def summary():
        return backups.summary()

    @router.post("/api/backups/run")
    def run_backup():
        ok, message = backups.run_backup()
        if ok:
            return {"ok": True, "message": message}
        return error(message, 409 if message == BUSY else 500)

    @router.put("/api/backups/schedule")
    def schedule(body: dict):
        try:
            return backups.save_schedule(body.get("enabled"), body.get("time"), body.get("keep"))
        except ValueError as problem:
            return error(str(problem), 400)
        except RuntimeError as problem:
            return error(str(problem), 500)

    @router.get("/api/backups/{name}/compare")
    def compare(name: str):
        try:
            return backups.compare(name)
        except LookupError as problem:
            return error(str(problem), 404)
        except RuntimeError as problem:
            return error(str(problem), 500)

    @router.post("/api/backups/{name}/restore", status_code=202)
    def restore(name: str):
        try:
            ok, message, safety = backups.restore(name)
        except LookupError as problem:
            return error(str(problem), 404)
        if ok:
            return {"ok": True, "safety_backup": safety}
        failure = {"ok": False, "message": message}
        if safety:
            failure["safety_backup"] = safety
        return JSONResponse(failure, status_code=409 if message == BUSY else 500)

    return router
