import json
import threading
import time

import pytest

import connection
from connection import ConnectionManager, ConnectionSettings, clean_host, load_settings, probe, save_settings, server_url
from tests.conftest import KEY


@pytest.mark.parametrize("text, host", [
    (" 10.0.0.4 ", "10.0.0.4"),
    ("mindForge.local", "mindForge.local"),
    ("http://10.0.0.4:8000/app/", "10.0.0.4"),
    ("ws://mindForge.local:8000/ws/session", "mindForge.local"),
    ("10.0.0.4:8000", "10.0.0.4"),
    ("", ""),
])
def test_clean_host_accepts(text, host):
    assert clean_host(text) == host


@pytest.mark.parametrize("text", ["10.0.0", "300.1.1.1", "two words", "fd7a:115c::1", "http://[::1]:8000", "a_b!", "-x.local", 7, None, "x" * 300])
def test_clean_host_refuses(text):
    with pytest.raises(ValueError):
        clean_host(text)


def test_server_url():
    assert server_url("10.0.0.4") == "wss://10.0.0.4:8000/ws/session"


def test_settings_round_trip(tmp_path):
    path = tmp_path / "friday" / "connection.json"
    settings = ConnectionSettings(mode="remote", local="10.0.0.4", remote="100.64.0.9", last="remote")
    save_settings(path, settings)
    assert load_settings(path) == settings


@pytest.mark.parametrize("text", [None, "not json", "[]", '{"mode": "sideways", "local": 5, "remote": "a b", "last": 1}'])
def test_missing_or_damaged_settings_give_defaults(tmp_path, text):
    path = tmp_path / "connection.json"
    if text is not None:
        path.write_text(text)
    assert load_settings(path) == ConnectionSettings(mode="auto", local="mindForge.local", remote="", last="local")


@pytest.mark.parametrize("body, answer", [
    (json.dumps({"gpu": None, "ram": {}, "cpu": {}}).encode(), True),
    (b"<html>a page</html>", False),
    (b'{"status": "ok"}', False),
    (b"[1]", False),
])
def test_probe_wants_fridays_status(mindforge, body, answer):
    mindforge.body = body
    assert probe("127.0.0.1", timeout=2, port=mindforge.port) is answer


def test_probe_refuses_a_machine_that_is_not_mindforge(mindforge, impostor):
    assert probe("127.0.0.1", timeout=2, port=impostor.port) is False
    assert impostor.asked == []  # it never saw the key


def test_probe_with_a_key_mindforge_does_not_know(mindforge):
    mindforge.key = "another"
    assert probe("127.0.0.1", timeout=2, port=mindforge.port) is False


def test_renewing_the_key(mindforge):
    connection.renew_key("127.0.0.1", port=mindforge.port)
    assert connection.pairing.load().key == "new-key"
    assert mindforge.asked[-1][2]["Authorization"] == "Bearer new-key"  # used at once, which retires the old one


@pytest.mark.parametrize("problem", ["no key", "refused", "impostor"])
def test_a_failed_renewal_keeps_the_key(mindforge, impostor, problem):
    before, port = connection.pairing.load(), mindforge.port
    if problem == "no key":
        mindforge.new_key = None
    elif problem == "refused":
        mindforge.key = "another"
    else:
        port = impostor.port
    with pytest.raises((ValueError, OSError)):
        connection.renew_key("127.0.0.1", port=port)
    assert connection.pairing.load() == before


def test_mindforge_unable_to_switch_leaves_the_old_key_working(mindforge):
    mindforge.can_switch = False
    with pytest.raises(ValueError, match="keeps its old one"):
        connection.renew_key("127.0.0.1", port=mindforge.port)
    assert connection.pairing.load().key == KEY
    assert probe("127.0.0.1", timeout=2, port=mindforge.port)


def test_no_answer_after_saving_keeps_the_new_key(mindforge, monkeypatch):
    monkeypatch.setattr(connection, "probe", lambda *a, **kw: False)
    with pytest.raises(ValueError, match="didn't answer"):
        connection.renew_key("127.0.0.1", port=mindforge.port)
    assert connection.pairing.load().key == "new-key"


def test_probe_when_not_paired(mindforge, monkeypatch, tmp_path):
    monkeypatch.setattr(connection.pairing, "PAIRING_PATH", tmp_path / "none.json")
    assert probe("127.0.0.1", timeout=2, port=mindforge.port) is False


def test_probe_nothing_there(mindforge):
    assert probe("127.0.0.1", timeout=0.5, port=1) is False
    assert probe("", timeout=0.5) is False


class Rig:
    """A manager whose jobs run at once, on the test's thread."""

    def __init__(self, tmp_path, up=(), idle=True, **settings):
        self.path = tmp_path / "connection.json"
        save_settings(self.path, ConnectionSettings(**{"local": "home", "remote": "away", **settings}))
        self.up = set(up)
        self.idle = idle
        self.applied, self.events, self.notes = [], [], []
        self.manager = ConnectionManager(
            self.path, apply=self._apply, publish=self.events.append, can_move=lambda quiet: self.idle, notify=self.notes.append,
            probe=lambda host: host in self.up,
            finders={"local": lambda: ["10.0.0.4"], "remote": self._no_tailscale})

    def _no_tailscale(self):
        raise ValueError("Tailscale isn't running")

    def _apply(self, url, quiet):
        if not self.idle:
            return False
        self.applied.append((url, quiet))
        return True

    def run(self):
        self.manager.run_waiting()

    @property
    def last(self):
        return self.events[-1]


HOME, AWAY = "wss://home:8000/ws/session", "wss://away:8000/ws/session"


def test_starts_on_the_side_last_used_in_auto_and_the_chosen_side_otherwise(tmp_path):
    assert Rig(tmp_path, mode="auto", last="remote").manager.url == AWAY
    assert Rig(tmp_path, mode="local", last="remote").manager.url == HOME
    assert Rig(tmp_path, mode="remote", remote="").manager.url == HOME  # nothing saved: the other side


def test_auto_first_check_switches_at_once(tmp_path):
    rig = Rig(tmp_path, up={"away"}, mode="auto")
    rig.manager.check()
    assert rig.applied == [(AWAY, False)]
    assert rig.last["via"] == "remote" and rig.last["current"] == "away"
    assert load_settings(rig.path).last == "remote"
    assert rig.notes


def test_auto_later_changes_need_two_checks(tmp_path):
    rig = Rig(tmp_path, up={"home", "away"}, mode="auto")
    rig.manager.check()
    rig.up = {"away"}
    rig.manager.check()
    assert rig.applied == []
    rig.up = {"home", "away"}   # one hiccup: starts over
    rig.manager.check()
    rig.up = {"away"}
    rig.manager.check()
    assert rig.applied == []
    rig.manager.check()
    assert rig.applied == [(AWAY, False)]


def test_auto_prefers_local_when_back_home(tmp_path):
    rig = Rig(tmp_path, up={"away"}, mode="auto", last="remote")
    rig.manager.check()
    rig.up = {"home", "away"}
    rig.manager.check()
    rig.manager.check()
    assert rig.applied == [(HOME, True)]


def test_failed_turn_switches_after_one_check(tmp_path):
    rig = Rig(tmp_path, up={"home"}, mode="auto")
    rig.manager.check()
    rig.up = {"away"}
    rig.manager.recheck()
    rig.run()
    assert rig.applied == [(AWAY, False)]


def test_auto_stays_put_when_nothing_answers(tmp_path):
    rig = Rig(tmp_path, mode="auto")
    rig.manager.check()
    rig.manager.check()
    assert rig.applied == []
    assert rig.last["answering"] is False


@pytest.mark.parametrize("saved", ["", "old"])
def test_auto_asks_tailscale_when_no_address_answers(tmp_path, saved):
    # Away from home the Settings page can't load, so Find can't be pressed there.
    rig = Rig(tmp_path, up={"100.64.0.3"}, mode="auto", remote=saved)
    rig.manager._finders["remote"] = lambda: ["100.64.0.2", "100.64.0.3"]
    rig.manager.check()
    assert rig.applied == [("wss://100.64.0.3:8000/ws/session", False)]
    assert load_settings(rig.path).remote == "100.64.0.3"


def test_an_address_tailscale_gives_that_does_not_answer_is_not_saved(tmp_path):
    rig = Rig(tmp_path, mode="auto")
    rig.manager._finders["remote"] = lambda: ["100.64.0.2"]
    rig.manager.check()
    assert rig.applied == [] and load_settings(rig.path).remote == "away"


def test_both_addresses_blank_still_starts(tmp_path):
    rig = Rig(tmp_path, mode="auto", local="", remote="")
    assert rig.manager.url == "wss://mindForge.local:8000/ws/session"


def test_one_check_after_an_outage_is_not_enough(tmp_path):
    rig = Rig(tmp_path, up={"home"}, mode="auto")
    rig.manager.check()
    rig.up = set()
    rig.manager.check()
    rig.up = {"away"}
    rig.manager.check()
    assert rig.applied == []
    rig.manager.check()
    assert rig.applied == [(AWAY, False)]


def test_auto_tries_the_usual_name_when_the_saved_addresses_are_wrong(tmp_path):
    rig = Rig(tmp_path, up={"mindForge.local"}, mode="auto")
    rig.manager.check()
    assert rig.applied == [("wss://mindForge.local:8000/ws/session", False)]
    assert load_settings(rig.path).local == "mindForge.local"


@pytest.mark.parametrize("before", ["local", "auto"])
def test_a_waiting_choice_that_stops_answering_changes_nothing(tmp_path, before):
    rig = Rig(tmp_path, up={"home", "away"}, mode=before, idle=False)
    rig.manager.set_mode("remote")
    rig.run()
    rig.manager.set_mode("remote")  # asked twice: still goes back to where it began
    rig.run()
    rig.up = {"home"}
    rig.idle = True
    rig.manager.retry()
    assert rig.applied == []
    assert load_settings(rig.path).mode == before
    assert "stopped answering" in rig.last["error"] and rig.last["waiting"] is False


def test_a_waiting_switch_is_not_probed_until_she_is_idle(tmp_path):
    rig = Rig(tmp_path, up={"home", "away"}, mode="local", idle=False)
    rig.manager.set_mode("remote")
    rig.run()
    rig.up = set()
    rig.manager.retry()
    assert rig.last["waiting"] is True


def test_replacing_the_address_cancels_a_waiting_switch_to_it(tmp_path):
    rig = Rig(tmp_path, up={"home", "away"}, mode="local", idle=False)
    rig.manager.set_mode("remote")
    rig.run()
    rig.manager.save_addresses("home", "dead")
    rig.run()
    rig.idle = True
    rig.manager.retry()
    assert rig.applied == [] and rig.last["waiting"] is False
    assert "dead" in rig.last["error"]


def test_a_slow_name_lookup_is_given_up(monkeypatch):
    release = threading.Event()
    monkeypatch.setattr(connection.socket, "getaddrinfo", lambda *a: release.wait(5))
    start = time.monotonic()
    assert connection.resolve("mindForge.local", timeout=0.1) is None
    assert time.monotonic() - start < 2
    release.set()
    assert connection.resolve("10.0.0.4") == "10.0.0.4"  # an address needs no lookup


def test_manual_mode_never_switches_by_itself(tmp_path):
    rig = Rig(tmp_path, up={"away"}, mode="local")
    rig.manager.check()
    rig.manager.check()
    assert rig.applied == []


def test_choosing_a_side_that_answers(tmp_path):
    rig = Rig(tmp_path, up={"home", "away"}, mode="local")
    rig.manager.set_mode("remote")
    rig.run()
    assert rig.applied == [(AWAY, False)]
    assert load_settings(rig.path).mode == "remote"


def test_choosing_a_side_that_does_not_answer_changes_nothing(tmp_path):
    rig = Rig(tmp_path, up={"home"}, mode="auto")
    rig.manager.set_mode("remote")
    rig.run()
    assert rig.applied == []
    assert load_settings(rig.path).mode == "auto"
    assert rig.last["mode"] == "auto" and "away" in rig.last["error"]
    assert rig.notes


def test_choosing_a_side_with_no_address(tmp_path):
    rig = Rig(tmp_path, up={"home"}, mode="auto", remote="")
    rig.manager.set_mode("remote")
    rig.run()
    assert load_settings(rig.path).mode == "auto"
    assert "address" in rig.last["error"]


def test_a_busy_switch_waits_and_the_newest_choice_wins(tmp_path):
    rig = Rig(tmp_path, up={"home", "away"}, mode="local", idle=False)
    rig.manager.set_mode("remote")
    rig.run()
    assert rig.applied == [] and rig.last["waiting"] is True
    rig.manager.set_mode("local")
    rig.run()
    rig.idle = True
    rig.manager.retry()
    assert rig.applied == [] and rig.last["waiting"] is False
    rig.idle = False
    rig.manager.set_mode("remote")
    rig.run()
    rig.idle = True
    rig.manager.retry()
    assert rig.applied == [(AWAY, False)] and rig.last["waiting"] is False


def test_saving_addresses_that_do_not_answer_keeps_them(tmp_path):
    rig = Rig(tmp_path, up={"away"}, mode="remote")
    rig.manager.save_addresses("192.168.7.7", "away")
    rig.run()
    assert load_settings(rig.path).local == "192.168.7.7"
    assert rig.applied == []


def test_saving_a_new_address_for_the_side_in_use_moves_to_it(tmp_path):
    rig = Rig(tmp_path, up={"home2"}, mode="local")
    rig.manager.save_addresses("home2", "away")
    rig.run()
    assert rig.applied == [("wss://home2:8000/ws/session", False)]


def test_saving_a_dead_address_for_the_side_in_use_says_so(tmp_path):
    rig = Rig(tmp_path, up={"home"}, mode="local")
    rig.manager.save_addresses("home2", "away")
    rig.run()
    assert rig.applied == []
    assert load_settings(rig.path).local == "home2"
    assert "home2" in rig.last["error"] and rig.last["current"] == "home"


def test_a_bad_address_is_refused_and_nothing_is_saved(tmp_path):
    rig = Rig(tmp_path, up={"home"}, mode="local")
    rig.manager.save_addresses("two words", "away2")
    rig.run()
    assert load_settings(rig.path).remote == "away"
    assert rig.last["error"]


def test_saving_tells_the_window_the_cleaned_addresses(tmp_path):
    rig = Rig(tmp_path, up={"home"}, mode="local")
    rig.manager.save_addresses("home", " http://10.0.0.9:8000/app/ ", "r1")
    rig.run()
    assert {"type": "server_saved", "local": "home", "remote": "10.0.0.9", "request": "r1"} in rig.events


def test_find_suggests_only(tmp_path):
    rig = Rig(tmp_path, mode="local")
    rig.manager.find("local")
    rig.run()
    assert rig.events[-1] == {"type": "server_found", "which": "local", "state": "done", "hosts": ["10.0.0.4"], "detail": ""}
    rig.manager.find("remote")
    rig.run()
    assert rig.events[-1]["state"] == "error" and "Tailscale" in rig.events[-1]["detail"]
    assert load_settings(rig.path).local == "home"


def test_unknown_requests_are_ignored(tmp_path):
    rig = Rig(tmp_path, mode="local")
    rig.manager.set_mode("sideways")
    rig.manager.find(["local"])
    rig.manager.set_mode(None)
    rig.run()
    assert rig.events == [] and rig.applied == []


def test_a_settings_file_that_cannot_be_written_is_reported(tmp_path, monkeypatch):
    rig = Rig(tmp_path, up={"home", "away"}, mode="local")
    monkeypatch.setattr(connection, "save_settings", lambda *a: (_ for _ in ()).throw(OSError("disk full")))
    rig.manager.save_addresses("home", "away3")
    rig.run()
    assert "disk full" in rig.last["error"]


def test_the_worker_checks_and_answers_requests(tmp_path):
    rig = Rig(tmp_path, up={"home", "away"}, mode="local")
    done = threading.Event()
    publish = rig.events.append
    rig.manager._publish = lambda e: (publish(e), done.set() if e.get("via") == "remote" else None)
    rig.manager.start()
    rig.manager.set_mode("remote")
    assert done.wait(3)
    rig.manager.stop()
