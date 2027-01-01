"""The Friday window: the backend's /app/ page in a chromeless window.

Runs as its own process (the tray starts it), so a window problem never
touches the tray or the microphone.
"""
import json
import os
import sys
from pathlib import Path
from urllib.parse import urlsplit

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
    """Remembers the window's size from resize events and saves it on close.

    The closing handler runs on the GTK thread, and asking pywebview for the
    window's size from there waits on that same thread: the window freezes
    instead of closing. So closing only writes the last size it was told.
    """

    def __init__(self, path: Path, size: tuple[int, int]):
        self._path = Path(path)
        self._size = size

    def resized(self, width: int, height: int) -> None:
        self._size = (width, height)

    def closing(self) -> None:
        try:
            save_size(self._path, *self._size)
        except Exception as exc:  # noqa: BLE001 - losing the size must never stop the close
            print(f"Could not save the window size ({exc})")


def start_options(storage_path: Path) -> dict:
    """Keep the webview's cache between openings (the avatar model is 25 MB)."""
    return {"gui": "gtk", "private_mode": False, "storage_path": str(storage_path)}


def main() -> None:
    import webview  # imported here so tests need no display

    url = window_url(backend_url(sys.argv, os.environ), os.environ.get("FRIDAY_FEED_PORT"))
    width, height = load_size(SIZE_PATH)
    window = webview.create_window("Friday", url, width=width, height=height, min_size=MIN_SIZE)
    tracker = SizeTracker(SIZE_PATH, (width, height))
    window.events.resized += tracker.resized
    window.events.closing += tracker.closing
    STORAGE_PATH.mkdir(parents=True, exist_ok=True)
    webview.start(**start_options(STORAGE_PATH))


if __name__ == "__main__":
    main()
