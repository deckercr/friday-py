import json
import subprocess

import pytest

from app import WindowLauncher
from window import PaneRoom, SizeTracker, backend_url, load_size, save_size, window_url


@pytest.mark.parametrize(
    "server_url, expected",
    [
        ("ws://mindForge.local:8000/ws/session", "http://mindForge.local:8000/app/"),
        ("wss://friday.example:9443/ws/session", "https://friday.example:9443/app/"),
        ("ws://10.0.0.5:8000/", "http://10.0.0.5:8000/app/"),
    ],
)
def test_window_url_from_server_url(server_url, expected):
    assert window_url(server_url) == expected


def test_size_round_trips(tmp_path):
    path = tmp_path / "sub" / "window.json"
    save_size(path, 1400, 900)
    assert load_size(path) == (1400, 900)


@pytest.mark.parametrize(
    "content",
    [None, "not json", json.dumps({"width": -5, "height": 800}), json.dumps({"width": "big"})],
)
def test_load_size_falls_back_on_bad_file(tmp_path, content):
    path = tmp_path / "window.json"
    if content is not None:
        path.write_text(content)
    assert load_size(path) == (1200, 800)


class FakeProcess:
    def __init__(self, poll_result=None, exits_on_terminate=True):
        self.poll_result = poll_result
        self.exits_on_terminate = exits_on_terminate
        self.terminated = False
        self.killed = False

    def poll(self):
        return self.poll_result

    def terminate(self):
        self.terminated = True

    def wait(self, timeout=None):
        if self.exits_on_terminate or self.killed:
            self.poll_result = 0
            return 0
        import subprocess

        raise subprocess.TimeoutExpired("window", timeout)

    def kill(self):
        self.killed = True


def _launcher(*processes):
    started = []
    queue = list(processes)

    def popen(command):
        started.append(command)
        return queue.pop(0)

    return WindowLauncher(["python", "window.py"], popen=popen), started


def test_open_starts_the_window_once_while_running():
    launcher, started = _launcher(FakeProcess(None))
    launcher.open()
    launcher.open()
    assert len(started) == 1


def test_open_starts_again_after_window_exits():
    launcher, started = _launcher(FakeProcess(0), FakeProcess(None))
    launcher.open()
    launcher.open()
    assert len(started) == 2


def test_close_terminates_a_running_window():
    process = FakeProcess(None)
    launcher, _ = _launcher(process)
    launcher.open()
    launcher.close()
    assert process.terminated and not process.killed


def test_close_kills_a_window_that_ignores_terminate():
    process = FakeProcess(None, exits_on_terminate=False)
    launcher, _ = _launcher(process)
    launcher.open()
    launcher.close()
    assert process.terminated and process.killed


def test_close_does_nothing_without_a_running_window():
    launcher, _ = _launcher()
    launcher.close()  # never opened
    exited = FakeProcess(0)
    launcher, _ = _launcher(exited)
    launcher.open()
    launcher.close()
    assert not exited.terminated and not exited.killed


# Asking a closing GTK window for its size deadlocks (the closing handler runs
# on the GTK thread and the size getter waits on it), so the tracker only uses
# sizes the resized event already gave it.
def test_closing_saves_the_last_resized_size_without_asking_the_window(tmp_path):
    path = tmp_path / "window.json"
    tracker = SizeTracker(path, (1200, 800))
    tracker.resized(1300, 850)
    tracker.resized(1400, 900)
    tracker.closing()
    assert load_size(path) == (1400, 900)


def test_closing_without_a_resize_keeps_the_opening_size(tmp_path):
    path = tmp_path / "window.json"
    tracker = SizeTracker(path, (1250, 820))
    tracker.closing()
    assert load_size(path) == (1250, 820)


def test_closing_survives_an_unwritable_path(tmp_path):
    blocker = tmp_path / "file"
    blocker.write_text("x")
    tracker = SizeTracker(blocker / "window.json", (1200, 800))
    tracker.closing()  # must not raise: losing the size must never stop the close


def test_window_url_carries_feed_port_when_set():
    assert window_url("ws://mindForge.local:8000/ws/session", "9000") == "http://mindForge.local:8000/app/?feed=9000"
    assert window_url("ws://mindForge.local:8000/ws/session", None) == "http://mindForge.local:8000/app/"


def test_start_options_keep_the_webview_cache(tmp_path):
    from window import start_options

    assert start_options(tmp_path / "webview") == {
        "gui": "gtk",
        "private_mode": False,
        "storage_path": str(tmp_path / "webview"),
    }


def test_the_window_uses_the_address_the_tray_passes():
    env = {"FRIDAY_SERVER_URL": "ws://env:8000/ws/session"}
    assert backend_url(["window.py", "ws://tray:8000/ws/session"], env) == "ws://tray:8000/ws/session"
    assert backend_url(["window.py"], env) == "ws://env:8000/ws/session"
    assert backend_url(["window.py"], {}) == "wss://mindForge.local:8000/ws/session"


def test_the_window_opens_the_page_the_tray_serves():
    launcher, started = _launcher(FakeProcess(None))
    launcher.url = "http://127.0.0.1:8766"
    launcher.open()
    assert started == [["python", "window.py", "http://127.0.0.1:8766"]]
    assert window_url("http://127.0.0.1:8766", "9000") == "http://127.0.0.1:8766/app/?feed=9000"


def test_the_window_makes_room_for_the_pane_and_forgets_it(tmp_path):
    path, resized = tmp_path / "window.json", []
    tracker = SizeTracker(path, (1000, 700))

    def resize(width, height):
        resized.append((width, height))
        tracker.resized(width, height)

    room = PaneRoom(tracker, resize, lambda: 1920)
    assert room.pane_open(672) == 672 and room.pane_open(672) == 672
    tracker.closing()
    assert load_size(path) == (1000, 700)  # not wider at every start
    room.pane_close()
    room.pane_close()
    assert resized == [(1672, 700), (1000, 700)]


@pytest.mark.parametrize("screen, width, extra", [(1280, 672, 280), (1000, 672, 0), (900, 672, 0), (1920, "672", 0), (1920, -5, 0), (1920, 10**9, 0), (1920, True, 0)])
def test_only_as_wide_as_the_screen(tmp_path, screen, width, extra):
    room = PaneRoom(SizeTracker(tmp_path / "w", (1000, 700)), lambda w, h: None, lambda: screen)
    assert room.pane_open(width) == extra
