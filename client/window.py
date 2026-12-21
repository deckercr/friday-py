"""The Friday window: the backend's /app/ page in a chromeless window.

Runs as its own process (the tray starts it), so a window problem never
touches the tray or the microphone.
"""
import json
import os
from pathlib import Path
from urllib.parse import urlsplit

from ws_client import SERVER_URL

SIZE_PATH = Path.home() / ".config" / "friday" / "window.json"
DEFAULT_SIZE = (1200, 800)
MIN_SIZE = (900, 600)


def window_url(server_url: str) -> str:
    parts = urlsplit(server_url)
    scheme = "https" if parts.scheme == "wss" else "http"
    return f"{scheme}://{parts.netloc}/app/"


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


def main() -> None:
    import webview  # imported here so tests need no display

    url = window_url(os.environ.get("FRIDAY_SERVER_URL", SERVER_URL))
    width, height = load_size(SIZE_PATH)
    window = webview.create_window("Friday", url, width=width, height=height, min_size=MIN_SIZE)

    def remember_size() -> None:
        try:
            save_size(SIZE_PATH, window.width, window.height)
        except Exception as exc:  # noqa: BLE001 - losing the size must not matter
            print(f"Could not save the window size ({exc})")

    window.events.closing += remember_size
    webview.start(gui="gtk")


if __name__ == "__main__":
    main()
