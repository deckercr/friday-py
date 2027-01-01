"""Friday's own title bar: the user's colors, at first purple running down into
the page's dark, with her icon. GTK draws it, so it replaces the desktop's.

The icon is only on this computer (see deploy/laptop/README.md); without one
the bar has none."""
import colorsys
import json
import re
import threading
from pathlib import Path

APP_ID = "friday"  # the desktop entry's name: by it the desktop finds the taskbar icon
ICON_PATH = Path.home() / ".config" / "friday" / "icon.png"
ICON_SIZE = 22
BUTTONS = ":minimize,maximize,close"
LOOK_PATH = Path.home() / ".config" / "friday" / "look.json"  # the last colors, for before Mindforge answers
STANDARD = ("#9f82dc", "#0d0f13", "gradient")  # top, bottom, gradient or solid


def _shade(color: str, strength: float, light: float) -> str:
    """The same hue, weaker and darker by these parts."""
    hue, l, s = colorsys.rgb_to_hls(*(int(color[i:i + 2], 16) / 255 for i in (1, 3, 5)))
    return "#" + "".join(f"{round(v * 255):02x}" for v in colorsys.hls_to_rgb(hue, l * light, s * strength))


def _text_on(color: str) -> str:
    r, g, b = (v / 12.92 if v <= 0.03928 else ((v + 0.055) / 1.055) ** 2.4
               for v in (int(color[i:i + 2], 16) / 255 for i in (1, 3, 5)))
    behind = 0.2126 * r + 0.7152 * g + 0.0722 * b
    return "#ffffff" if 1.05 / (behind + 0.05) >= (behind + 0.05) / 0.05 else "#000000"


def css(top: str, bottom: str, bar: str) -> bytes:
    """The bar in these colors, and dimmed for when another window is in use."""
    def rules(state: str, top: str, middle: str) -> str:
        fill = f"linear-gradient(to bottom, {top}, {middle} 45%, {bottom})" if bar == "gradient" else f"image({top})"
        words = _text_on(middle if bar == "gradient" else top)
        return (f".friday-bar{state} {{ background: {fill}; border: 0; box-shadow: none; min-height: 34px; padding: 0 8px; }}\n"
                f".friday-bar{state} .title, .friday-bar{state} button {{ color: {words}; font-weight: 700; }}\n")

    middle = _shade(top, 0.73, 0.61)
    return (rules("", top, middle) + rules(":backdrop", _shade(top, 0.41, 0.59), _shade(middle, 0.75, 0.62))).encode()


def _good(top, bottom, bar) -> bool:
    return all(isinstance(c, str) and re.fullmatch(r"#[0-9a-f]{6}", c) for c in (top, bottom)) and bar in ("gradient", "solid")


def load_look(path: Path) -> tuple[str, str, str]:
    try:
        kept = json.loads(path.read_text())
        look = kept["top"], kept["bottom"], kept["bar"]
    except (OSError, ValueError, KeyError, TypeError):
        return STANDARD
    return look if _good(*look) else STANDARD


class Bar:
    """The title bar and its colors. The page may set them: only plain colors get
    through, since they end up in a style sheet."""

    def __init__(self, look_path: Path = LOOK_PATH, show=None):
        self._path, self._show, self._styles = look_path, show or self._restyle, None
        self._lock = threading.Lock()  # each call of the page comes in a thread of its own

    def put_on(self, window) -> None:
        import gi

        gi.require_version("Gtk", "3.0")
        from gi.repository import Gtk

        self._styles = Gtk.CssProvider()
        self._styles.load_from_data(css(*load_look(self._path)))
        Gtk.StyleContext.add_provider_for_screen(window.get_screen(), self._styles, Gtk.STYLE_PROVIDER_PRIORITY_APPLICATION + 1)
        put_on(window)

    def set_bar(self, top, bottom, bar) -> bool:
        if not _good(top, bottom, bar):
            return False
        with self._lock:
            try:
                self._path.parent.mkdir(parents=True, exist_ok=True)
                fresh = self._path.with_suffix(".new")
                fresh.write_text(json.dumps({"top": top, "bottom": bottom, "bar": bar}))
                fresh.replace(self._path)
            except OSError as exc:
                print(f"Could not keep the title bar's colors ({exc})")
            self._show(css(top, bottom, bar))
        return True

    def _restyle(self, styles: bytes) -> None:
        """The page calls from a thread of its own; GTK wants its own thread."""
        from gi.repository import GLib

        def on_gtk() -> bool:
            if self._styles is not None:
                self._styles.load_from_data(styles)
            return False

        GLib.idle_add(on_gtk)


def name_the_app() -> None:
    """Before the first window: which desktop entry it belongs to."""
    from gi.repository import GLib

    GLib.set_prgname(APP_ID)


def put_on(window, icon_path: Path = ICON_PATH) -> None:
    """Gives the GTK window the bar, without its colors; only works before it is shown."""
    import gi

    gi.require_version("Gtk", "3.0")
    from gi.repository import Gdk, Gtk

    Gtk.Settings.get_default().props.gtk_application_prefer_dark_theme = True  # light buttons
    bar = Gtk.HeaderBar(title=window.get_title(), show_close_button=True, has_subtitle=False)
    bar.set_decoration_layout(BUTTONS)
    bar.get_style_context().add_class("friday-bar")
    icon = _icon(icon_path, Gdk, Gtk)
    if icon is not None:
        bar.pack_start(icon)
    bar.show_all()
    window.set_titlebar(bar)


def _icon(path: Path, Gdk, Gtk):
    from gi.repository import GdkPixbuf, GLib

    try:  # twice as fine, for a scaled screen
        pixels = GdkPixbuf.Pixbuf.new_from_file_at_size(str(path), ICON_SIZE * 2, ICON_SIZE * 2)
    except GLib.Error as exc:
        print(f"No icon in the title bar ({exc.message})")
        return None
    return Gtk.Image.new_from_surface(Gdk.cairo_surface_create_from_pixbuf(pixels, 2, None))
