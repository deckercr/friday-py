import subprocess
import threading
from datetime import datetime, timedelta

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.backups import Backups, backups_router

OK = subprocess.CompletedProcess([], 0, "", "")


class Recorder:
    def __init__(self, fail=None, on_call=None):
        self.calls = []
        self.fail = fail or (lambda cmd: None)
        self.on_call = on_call

    def __call__(self, cmd, **kwargs):
        if "is-active" in cmd:  # status polling is not what these tests assert on
            return subprocess.CompletedProcess(cmd, 3, "inactive\n", "")
        self.calls.append((cmd, kwargs))
        if self.on_call:
            self.on_call(cmd, kwargs)
        failure = self.fail(cmd)
        if failure is not None:
            return subprocess.CompletedProcess(cmd, 1, "", failure)
        return subprocess.CompletedProcess(cmd, 0, "", "")


def make(tmp_path, run=None, database_url="postgresql:///friday", **kwargs):
    (tmp_path / "dumps").mkdir(exist_ok=True)
    return Backups(tmp_path / "dumps", database_url, tmp_path / "repo", tmp_path / "units",
                   tmp_path / "cfg" / "backup.env", tmp_path / "state" / "restore-status.json",
                   run=run or Recorder(), **kwargs)


def dump(tmp_path, name, size=1):
    (tmp_path / "dumps").mkdir(exist_ok=True)
    (tmp_path / "dumps" / name).write_bytes(b"x" * size)


def test_summary_lists_dumps_newest_first_with_sizes_and_total(tmp_path):
    dump(tmp_path, "friday-20261220-033000.dump", 10)
    dump(tmp_path, "friday-20261221-033000.dump", 20)
    dump(tmp_path, "friday-20261221-040000-before-restore.dump", 5)
    dump(tmp_path, "friday-20261221-033000.dump.partial", 99)
    dump(tmp_path, "notes.txt", 99)
    summary = make(tmp_path).summary()
    assert [d["name"] for d in summary["dumps"]] == [
        "friday-20261221-040000-before-restore.dump", "friday-20261221-033000.dump",
        "friday-20261220-033000.dump"]
    assert [d["size"] for d in summary["dumps"]] == [5, 20, 10]
    assert summary["count"] == 3 and summary["total_size"] == 35
    assert datetime.fromisoformat(summary["dumps"][1]["time"]) == datetime(2026, 12, 21, 3, 30).astimezone()
    assert summary["running"] is False and summary["last_restore"] is None


def test_summary_reads_schedule_and_keep(tmp_path):
    b = make(tmp_path)
    s = b.summary()
    assert s["schedule"]["time"] == "03:30" and s["keep"] == 14
    (tmp_path / "units" / "friday-backup.timer.d").mkdir(parents=True)
    (tmp_path / "units" / "friday-backup.timer.d" / "schedule.conf").write_text(
        "[Timer]\nOnCalendar=\nOnCalendar=*-*-* 22:15\n")
    (tmp_path / "cfg").mkdir()
    (tmp_path / "cfg" / "backup.env").write_text("KEEP=7\n")
    s = b.summary()
    assert s["schedule"]["time"] == "22:15" and s["keep"] == 7


def test_summary_folder_under_home_is_shown_with_tilde(tmp_path, monkeypatch):
    monkeypatch.setattr("pathlib.Path.home", lambda: tmp_path)
    assert make(tmp_path).summary()["folder"] == "~/dumps"


def test_backup_now_runs_the_service_and_refuses_a_second(tmp_path):
    started, release = threading.Event(), threading.Event()

    def on_call(cmd, kwargs):
        if "start" in cmd:
            started.set()
            release.wait(5)

    run = Recorder(on_call=on_call)
    b = make(tmp_path, run=run)
    result = []
    thread = threading.Thread(target=lambda: result.append(b.run_backup()))
    thread.start()
    assert started.wait(5)
    assert b.run_backup() == (False, "a backup or restore is already running")
    assert b.summary()["running"] is True
    release.set()
    thread.join()
    assert result == [(True, "backup finished")]
    cmd, kwargs = [c for c in run.calls if "start" in c[0]][0]
    assert cmd == ["systemctl", "--user", "start", "friday-backup.service"]
    assert kwargs["timeout"] == 300


def test_save_schedule_writes_dropin_and_enables_timer(tmp_path):
    run = Recorder()
    b = make(tmp_path, run=run)
    (tmp_path / "cfg").mkdir()
    (tmp_path / "cfg" / "backup.env").write_text("OTHER=1\nKEEP=9\n")
    b.save_schedule(True, "04:05", 20)
    assert (tmp_path / "units" / "friday-backup.timer.d" / "schedule.conf").read_text() == \
        "[Timer]\nOnCalendar=\nOnCalendar=*-*-* 04:05\n"
    assert (tmp_path / "cfg" / "backup.env").read_text() == "OTHER=1\nKEEP=20\n"
    cmds = [c[0] for c in run.calls]
    assert cmds[0] == ["systemctl", "--user", "daemon-reload"]
    assert cmds[1] == ["systemctl", "--user", "enable", "--now",
                       str(tmp_path / "repo" / "deploy" / "mindforge" / "friday-backup.timer")]


def test_save_schedule_off_then_on_enables_by_repo_path(tmp_path):
    run = Recorder()
    b = make(tmp_path, run=run)
    b.save_schedule(False, "03:30", 14)
    b.save_schedule(True, "03:30", 14)
    last = [c[0] for c in run.calls if "enable" in c[0] or "disable" in c[0]]
    assert last[0] == ["systemctl", "--user", "disable", "--now", "friday-backup.timer"]
    assert last[1][3:] == ["--now", str(tmp_path / "repo" / "deploy" / "mindforge" / "friday-backup.timer")]


def test_save_schedule_puts_files_back_when_systemctl_fails(tmp_path):
    dropin = tmp_path / "units" / "friday-backup.timer.d" / "schedule.conf"
    env = tmp_path / "cfg" / "backup.env"
    dropin.parent.mkdir(parents=True)
    env.parent.mkdir()
    dropin.write_text("[Timer]\nOnCalendar=\nOnCalendar=*-*-* 01:00\n")
    env.write_text("KEEP=9\n")
    run = Recorder(fail=lambda cmd: "no unit" if "enable" in cmd else None)
    with pytest.raises(RuntimeError, match="no unit"):
        make(tmp_path, run=run).save_schedule(True, "05:00", 30)
    assert "01:00" in dropin.read_text() and env.read_text() == "KEEP=9\n"
    assert run.calls[-1][0] == ["systemctl", "--user", "daemon-reload"]
    # with nothing there before, the failed save leaves nothing behind
    dropin.unlink()
    env.unlink()
    with pytest.raises(RuntimeError):
        make(tmp_path, run=run).save_schedule(True, "05:00", 30)
    assert not dropin.exists() and not env.exists()


def test_non_ascii_digits_are_not_dump_names(tmp_path):
    dump(tmp_path, "friday-\u0662\u0660\u0662\u0666\u0661\u0662\u0662\u0661-033000.dump")
    assert make(tmp_path).summary()["count"] == 0


def test_save_schedule_off_disables_timer(tmp_path):
    run = Recorder()
    make(tmp_path, run=run).save_schedule(False, "03:30", 14)
    cmds = [c[0] for c in run.calls]
    assert ["systemctl", "--user", "disable", "--now", "friday-backup.timer"] in cmds
    assert not any("enable" in c for c in cmds)


@pytest.mark.parametrize("time,keep", [("25:00", 14), ("3:5", 14), ("03:30", 2), ("03:30", 61), ("03:30", True)])
def test_save_schedule_rejects_bad_time_or_keep(tmp_path, time, keep):
    run = Recorder()
    b = make(tmp_path, run=run)
    with pytest.raises(ValueError):
        b.save_schedule(True, time, keep)
    assert run.calls == [] and not (tmp_path / "units").exists()
    client = TestClient(_app(b))
    response = client.put("/api/backups/schedule", json={"enabled": True, "time": time, "keep": keep})
    assert response.status_code == 400


def _app(b):
    app = FastAPI()
    app.include_router(backups_router(b))
    return app


def test_compare_counts_rows_newer_than_the_dump(tmp_path, db_url):
    import psycopg
    name = "friday-20261221-120000.dump"
    dump(tmp_path, name)
    cut = datetime(2026, 12, 21, 12, 0).astimezone()
    hour = timedelta(hours=1)
    with psycopg.connect(db_url, autocommit=True) as conn:
        person = conn.execute("select id from people limit 1").fetchone()[0]
        conv = conn.execute(
            "insert into conversations (speaker_id, client, started_at, last_turn_at) "
            "values (%s, 'tray', %s, %s) returning id", (person, cut, cut)).fetchone()[0]
        for offset, forgotten in ((-2, False), (1, False), (2, False), (3, True)):
            conn.execute(
                "insert into messages (conversation_id, speaker_id, role, content, created_at, forgotten_at) "
                "values (%s, %s, 'user', 'hi', %s, %s)",
                (conv, person, cut + offset * hour, cut if forgotten else None))
        conn.execute("update memories set updated_at = %s", (cut - 48 * hour,))
        for text, at in (("old", cut - 24 * hour), ("new", cut + hour)):
            conn.execute("insert into memories (owner_layer, text, created_at, updated_at) "
                         "values ('household', %s, %s, %s)", (text, at, at))
        conn.execute("insert into memories (owner_layer, text, updated_at, replaced_by) "
                     "values ('household', 'gone', %s, (select id from memories where text = 'new'))",
                     (cut + 5 * hour,))
        seeded = conn.execute("select count(*) from memories where text not in ('old', 'new', 'gone')").fetchone()[0]
    result = make(tmp_path, database_url=db_url).compare(name)
    assert result["now"]["messages"] == 3
    assert result["now"]["facts"] == seeded + 2
    assert result["since"] == {"messages": 2, "facts": 1}
    assert datetime.fromisoformat(result["now"]["newest_message"]) == cut + 2 * hour
    assert datetime.fromisoformat(result["dump_time"]) == cut


@pytest.mark.parametrize("name", ["../friday-20261221-033000.dump", "friday-20261221-033000.dump/../x",
                                  "/etc/passwd", "friday-20261221-033000.sql", "friday-20261221-033000.dump"])
def test_restore_refuses_unknown_or_path_names(tmp_path, name):
    run = Recorder()
    b = make(tmp_path, run=run)
    with pytest.raises(LookupError):
        b.restore(name)
    with pytest.raises(LookupError):
        b.compare(name)
    assert run.calls == []
    client = TestClient(_app(b))
    assert client.post("/api/backups/friday-20261221-033000.dump/restore").status_code == 404
    assert client.get("/api/backups/friday-20261221-033000.dump/compare").status_code == 404


def test_restore_makes_a_labelled_safety_backup_then_starts_systemd_run(tmp_path):
    name = "friday-20261221-033000.dump"
    dump(tmp_path, name)

    def on_call(cmd, kwargs):
        if cmd[0].endswith("backup.sh"):
            dump(tmp_path, "friday-20261221-090000-before-restore.dump")

    run = Recorder(on_call=on_call)
    b = make(tmp_path, run=run)
    assert b.restore(name) == (True, "restore starting", "friday-20261221-090000-before-restore.dump")
    safety, reset = run.calls[0], run.calls[1]
    assert safety[0] == [str(tmp_path / "repo" / "deploy" / "mindforge" / "backup.sh")]
    assert safety[1]["env"]["BACKUP_LABEL"] == "before-restore"
    assert safety[1]["env"]["BACKUP_DIR"] == str(tmp_path / "dumps")
    assert reset[0] == ["systemctl", "--user", "stop", "friday-restore.timer"]
    assert run.calls[2][0] == ["systemctl", "--user", "reset-failed", "friday-restore.service", "friday-restore.timer"]
    start = run.calls[3]
    assert start[0] == [
        "systemd-run", "--user", "--unit=friday-restore", "--on-active=2s", "--timer-property=AccuracySec=100ms",
        f"--setenv=FRIDAY_RESTORE_STATUS={tmp_path / 'state' / 'restore-status.json'}",
        str(tmp_path / "repo" / "deploy" / "mindforge" / "restore.sh"), str(tmp_path / "dumps" / name)]
    assert b._raw_status()["state"] == "running"


def test_restore_route_answers_202(tmp_path):
    name = "friday-20261221-033000.dump"
    dump(tmp_path, name)
    response = TestClient(_app(make(tmp_path))).post(f"/api/backups/{name}/restore")
    assert response.status_code == 202 and response.json() == {"ok": True, "safety_backup": None}


def test_restore_stops_if_the_safety_backup_fails(tmp_path):
    name = "friday-20261221-033000.dump"
    dump(tmp_path, name)
    run = Recorder(fail=lambda cmd: "disk full" if cmd[0].endswith("backup.sh") else None)
    b = make(tmp_path, run=run)
    ok, message, safety = b.restore(name)
    assert not ok and "disk full" in message and safety is None
    assert len(run.calls) == 1
    assert not any("systemd-run" in c[0] for c in run.calls)
    response = TestClient(_app(make(tmp_path, run=run))).post(f"/api/backups/{name}/restore")
    assert response.status_code == 500


def active_for(*units_active):
    """A run fake where `systemctl --user is-active` reports the given units active."""
    def run(cmd, **kwargs):
        if "is-active" in cmd:
            lines = [("active" if u in units_active else "inactive") for u in cmd[3:]]
            return subprocess.CompletedProcess(cmd, 0, "\n".join(lines) + "\n", "")
        return subprocess.CompletedProcess(cmd, 0, "", "")
    return run


def write_running(tmp_path):
    (tmp_path / "state").mkdir(exist_ok=True)
    (tmp_path / "state" / "restore-status.json").write_text(
        '{"state": "running", "dump": "friday-20261221-033000.dump", "message": "x", "at": "t"}')


def test_stale_running_status_is_failed_and_does_not_block(tmp_path):
    name = "friday-20261221-033000.dump"
    dump(tmp_path, name)
    write_running(tmp_path)
    b = make(tmp_path, run=active_for())
    summary = b.summary()
    assert summary["running"] is False
    assert summary["last_restore"]["state"] == "failed"
    assert summary["last_restore"]["message"] == "restore stopped without finishing"
    assert b.restore(name)[0] is True


def test_running_status_with_active_restore_unit_blocks(tmp_path):
    name = "friday-20261221-033000.dump"
    dump(tmp_path, name)
    write_running(tmp_path)
    for unit in ("friday-restore.service", "friday-restore.timer"):
        b = make(tmp_path, run=active_for(unit))
        assert b.summary()["running"] is True and b.summary()["last_restore"]["state"] == "running"
        assert b.restore(name) == (False, "a backup or restore is already running", None)
        assert b.run_backup() == (False, "a backup or restore is already running")


def test_timer_started_backup_blocks_everything(tmp_path):
    name = "friday-20261221-033000.dump"
    dump(tmp_path, name)
    b = make(tmp_path, run=active_for("friday-backup.service"))
    assert b.summary()["running"] is True
    assert b.run_backup() == (False, "a backup or restore is already running")
    assert b.restore(name) == (False, "a backup or restore is already running", None)
    assert TestClient(_app(b)).post(f"/api/backups/{name}/restore").status_code == 409
    assert TestClient(_app(b)).post("/api/backups/run").status_code == 409


def test_systemd_run_raising_writes_failed_status(tmp_path):
    name = "friday-20261221-033000.dump"
    dump(tmp_path, name)

    def run(cmd, **kwargs):
        if cmd[0] == "systemd-run":
            raise OSError("no systemd")
        return subprocess.CompletedProcess(cmd, 0, "", "")

    b = make(tmp_path, run=run)
    ok, message, _ = b.restore(name)
    assert not ok and "no systemd" in message
    assert b.last_restore()["state"] == "failed" and "no systemd" in b.last_restore()["message"]
    assert b.summary()["running"] is False


def test_systemd_run_failure_still_reports_the_safety_backup(tmp_path):
    name = "friday-20261221-033000.dump"
    dump(tmp_path, name)

    def run(cmd, **kwargs):
        if cmd[0].endswith("backup.sh"):
            dump(tmp_path, "friday-20261221-090000-before-restore.dump")
        if cmd[0] == "systemd-run":
            return subprocess.CompletedProcess(cmd, 1, "", "boom")
        return subprocess.CompletedProcess(cmd, 0, "", "")

    response = TestClient(_app(make(tmp_path, run=run))).post(f"/api/backups/{name}/restore")
    assert response.status_code == 500
    assert response.json()["safety_backup"] == "friday-20261221-090000-before-restore.dump"
    assert "boom" in response.json()["message"]
