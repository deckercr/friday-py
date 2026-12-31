"""Friday's own title bar: purple running down into the page's dark, with her
icon and light buttons. GTK draws it, so it replaces the desktop's.

The icon is only on this computer (see deploy/laptop/README.md); without one
the bar has none."""
from pathlib import Path

APP_ID = "friday"  # the desktop entry's name: by it the desktop finds the taskbar icon
ICON_PATH = Path.home() / ".config" / "friday" / "icon.png"
ICON_SIZE = 22
BUTTONS = ":minimize,maximize,close"
CSS = b"""
.friday-bar { background: linear-gradient(to bottom, #9f82dc, #5b3f97 45%, #0d0f13);
  border: 0; box-shadow: none; min-height: 34px; padding: 0 8px; }
.friday-bar:backdrop { background: linear-gradient(to bottom, #5f5080, #382c57 45%, #0d0f13); }
.friday-bar .title { color: #ffffff; font-weight: 700; }
.friday-bar:backdrop .title { color: #b9b3c9; }
"""


def name_the_app() -> None:
    """Before the first window: which desktop entry it belongs to."""
    from gi.repository import GLib

    GLib.set_prgname(APP_ID)


def put_on(window, icon_path: Path = ICON_PATH) -> None:
    """Gives the GTK window the bar; only works before it is shown."""
    import gi

    gi.require_version("Gtk", "3.0")
    from gi.repository import Gdk, Gtk

    css = Gtk.CssProvider()
    css.load_from_data(CSS)
    Gtk.StyleContext.add_provider_for_screen(window.get_screen(), css, Gtk.STYLE_PROVIDER_PRIORITY_APPLICATION + 1)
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
