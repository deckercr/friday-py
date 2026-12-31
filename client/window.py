"""The Friday window: the backend's /app/ page in a chromeless window.

Runs as its own process (the tray starts it), so a window problem never
touches the tray or the microphone.
"""
import json
import os
import sys
from pathlib import Path
from urllib.parse import urlsplit

import title_bar
from ws_client import SERVER_URL

SIZE_PATH = Path.home() / ".config" / "friday" / "window.json"
DEFAULT_SIZE = (1200, 800)
MIN_SIZE = (900, 600)
STORAGE_PATH = Path.home() / ".local" / "share" / "friday" / "webview"


def window_url(server_url: str, feed_port: str | None = None) -> str:
    parts = urlsplit(server_url)
    scheme = "https" if parts.scheme == "wss" else "http"
    url = f"{scheme}://{parts.netloc}/app/"
    return f"{url}?feed={feed_port}" if feed_port else url


def backend_url(argv: list[str], environ) -> str:
    """Where the page is: at the address the tray passes (its own), or straight at the backend."""
    return argv[1] if len(argv) > 1 else environ.get("FRIDAY_SERVER_URL", SERVER_URL)


def load_size(path: Path) -> tuple[int, int]:
    try:
        data = json.loads(Path(path).read_text())
        width, height = data["width"], data["height"]
    except (OSError, ValueError, KeyError, TypeError):
        return DEFAULT_SIZE
    for value in (width, height):
        if type(value) is not int or value <= 0:
            return DEFAULT_SIZE
    return width, height


def save_size(path: Path, width: int, height: int) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"width": width, "height": height}))


class SizeTracker:
    """Remembers the page's size as it changes and saves it on close.

    The closing handler runs on the GTK thread, and asking pywebview for the
    window's size from there waits on that same thread: the window freezes
    instead of closing. So closing only writes the last size it was told.
    """

    def __init__(self, path: Path, size: tuple[int, int]):
        self._path = Path(path)
        self._size = size
        self.extra = 0  # how much of the width is there only for the Qwen pane

    def resized(self, width: int, height: int) -> None:
        self._size = (width, height)

    @property
    def size(self) -> tuple[int, int]:
        return self._size

    def closing(self) -> None:
        try:
            width, height = self._size
            save_size(self._path, max(width - self.extra, MIN_SIZE[0]) if self.extra else width, height)
        except Exception as exc:  # noqa: BLE001 - losing the size must never stop the close
            print(f"Could not save the window size ({exc})")


class PaneRoom:
    """What the page may ask of its window, besides the title bar's colors: be wider for the Qwen
    pane, as far as the screen allows, and go back."""

    def __init__(self, tracker: SizeTracker, resize, screen_width):
        self._tracker, self._resize, self._screen_width = tracker, resize, screen_width

    def pane_open(self, width) -> int:
        if not self._tracker.extra and type(width) is int and 0 < width <= 2000:
            now, height = self._tracker.size
            extra = min(width, self._screen_width() - now)
            if extra > 0:
                self._tracker.extra = extra
                self._resize(now + extra, height)
        return self._tracker.extra

    def pane_close(self) -> None:
        extra, self._tracker.extra = self._tracker.extra, 0
        if extra:
            now, height = self._tracker.size
            self._resize(max(now - extra, MIN_SIZE[0]), height)


def dress(native, tracker: SizeTracker, put_on) -> None:
    """The GTK window just before it is shown: gets Friday's title bar, or
    keeps the desktop's if that fails. The size kept is the page's: with the
    bar, the window's own counts bar and shadow too and would grow each time."""
    native.get_child().connect("size-allocate", lambda page, room: tracker.resized(room.width, room.height))
    try:
        put_on(native)
    except Exception as exc:  # noqa: BLE001 - a plain bar is better than no window
        print(f"Could not put on the title bar ({exc})")


def start_options(storage_path: Path) -> dict:
    """Keep the webview's cache between openings (the avatar model is 25 MB)."""
    return {"gui": "gtk", "private_mode": False, "storage_path": str(storage_path)}


def main() -> None:
    import webview  # imported here so tests need no display

    title_bar.name_the_app()

    url = window_url(backend_url(sys.argv, os.environ), os.environ.get("FRIDAY_FEED_PORT"))
    width, height = load_size(SIZE_PATH)
    window = webview.create_window("Friday", url, width=width, height=height, min_size=MIN_SIZE)
    tracker = SizeTracker(SIZE_PATH, (width, height))
    # The narrowest screen: which one the window is on can't be told on Wayland.
    room = PaneRoom(tracker, window.resize, lambda: min((s.width for s in webview.screens), default=0))
    bar = title_bar.Bar()
    window.expose(room.pane_open, room.pane_close, bar.set_bar)
    window.events.before_show += lambda: dress(window.native, tracker, bar.put_on)
    window.events.closing += tracker.closing
    STORAGE_PATH.mkdir(parents=True, exist_ok=True)
    webview.start(**start_options(STORAGE_PATH))


if __name__ == "__main__":
    main()
