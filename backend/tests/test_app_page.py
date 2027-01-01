import re
from pathlib import Path

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from fastapi.testclient import TestClient

from app.pages import FreshPages
from app.status import status_router

FRONTEND = Path(__file__).resolve().parents[2] / "frontend"


class FakeStatus:
    def snapshot(self):
        return {
            "gpu": None,
            "ram": {"used_mb": 1, "total_mb": 2},
            "cpu": {"load_pct": 3, "threads": 4},
        }


def make_client():
    app = FastAPI()
    app.include_router(status_router(FakeStatus()))
    app.mount("/app", FreshPages(directory=str(FRONTEND / "app"), html=True), name="app")
    app.mount("/", StaticFiles(directory=str(FRONTEND), html=True), name="frontend")
    return TestClient(app)


def settings_js(client):
    """Everything behind the Settings tab, one file per card."""
    parts = sorted((FRONTEND / "app" / "settings").glob("*.js"))
    return "".join(client.get(f"/app/{name}").text for name in ("settings.js", *(f"settings/{part.name}" for part in parts)))


def test_every_script_of_the_page_is_served():
    c = make_client()
    names = re.findall(r'<script[^>]* src="([^"]+)"', c.get("/app/").text)
    assert "settings/sound.js" in names and len(names) == len(set(names))
    assert {f"settings/{p.name}" for p in (FRONTEND / "app" / "settings").glob("*.js")} <= set(names)
    for name in names:
        assert c.get("/app/" + name).status_code == 200, name


def test_app_page_is_served():
    r = make_client().get("/app/")
    assert r.status_code == 200
    for needle in ('id="status"', 'id="tabs"', 'data-tab="code"', 'data-tab="settings"'):
        assert needle in r.text


def test_app_assets_are_served():
    c = make_client()
    assert c.get("/app/status.js").status_code == 200
    assert c.get("/app/app.css").status_code == 200
    assert c.get("/app/chat.js").status_code == 200


def test_app_page_has_chat_box_and_light():
    r = make_client().get("/app/")
    for needle in ('id="chat-input"', 'id="chat-send"', 'id="light"'):
        assert needle in r.text


def test_api_status_not_shadowed_by_static():
    r = make_client().get("/api/status")
    assert r.status_code == 200
    assert r.json()["cpu"]["threads"] == 4


def test_old_page_still_at_root():
    r = make_client().get("/")
    assert r.status_code == 200
    assert "Hold to talk" in r.text


def test_code_tab_assets_are_served():
    c = make_client()
    for path in ("/app/code.js", "/app/vendor/highlight.min.js", "/app/vendor/highlight-dark.min.css"):
        assert c.get(path).status_code == 200, path


def test_app_page_has_code_list():
    assert 'id="code-list"' in make_client().get("/app/").text


def test_her_panel_can_be_resized():
    c = make_client()
    page = c.get("/app/").text
    assert 'id="side-edge" role="separator"' in page and 'src="panel.js"' in page
    assert c.get("/app/panel.js").status_code == 200


def test_avatar_page_and_vendored_modules_are_served():
    c = make_client()
    page = c.get("/app/").text
    assert 'id="avatar"' in page and "importmap" in page
    for path in (
        "/app/avatar.js",
        "/app/vendor/three/build/three.module.js",
        "/app/vendor/three/examples/jsm/loaders/GLTFLoader.js",
        "/app/vendor/three/examples/jsm/controls/OrbitControls.js",
        "/app/vendor/three/examples/jsm/utils/BufferGeometryUtils.js",
        "/app/vendor/three-vrm/three-vrm.module.min.js",
    ):
        assert c.get(path).status_code == 200, path


def test_import_map_addresses_are_valid_and_served():
    import json
    import re

    c = make_client()
    page = c.get("/app/").text
    raw = re.search(r'<script type="importmap">(.*?)</script>', page, re.S).group(1)
    imports = json.loads(raw)["imports"]
    for key, addr in imports.items():
        assert addr.startswith(("./", "../", "/", "http")), (key, addr)
        if not key.endswith("/"):
            assert c.get("/app/" + addr.removeprefix("./")).status_code == 200, (key, addr)


def test_page_has_avatar_loading_progress():
    html = make_client().get("/app/").text
    assert 'id="avatar-box"' in html
    assert 'id="avatar-fill"' in html
    tag = re.search(r'<div[^>]*id="avatar-loading"[^>]*>', html)
    assert tag, "avatar-loading overlay missing"
    assert "hidden" not in tag.group(0)


def test_page_hides_avatar_box_if_module_fails():
    html = make_client().get("/app/").text
    tag = re.search(r'<script type="module"[^>]*avatar\.js[^>]*>', html)
    assert tag, "avatar module script missing"
    assert "onerror=" in tag.group(0)
    assert "avatar-box" in tag.group(0)
    assert "setTimeout" in html and "window.fridayAvatar" in html


def test_settings_script_is_served():
    c = make_client()
    assert c.get("/app/settings.js").status_code == 200
    assert "/api/settings" in c.get("/app/store.js").text and "/api/services" in settings_js(c)


def test_page_has_settings_controls():
    html = make_client().get("/app/").text
    assert "settings.js" in html
    assert 'id="voice-speed"' in html
    assert 'name="voice"' in html
    assert 'id="mute-switch"' in html
    assert 'role="switch"' in html
    assert 'id="restart-voice"' in html
    assert "Settings come later" not in html


def test_page_has_mic_status_and_device_pickers():
    html = make_client().get("/app/").text
    assert 'id="mic-row"' in html and 'id="mic-dot"' in html and 'id="mic-text"' in html
    assert 'id="mic-level"' in html
    assert '<select id="mic-select"' in html
    assert '<select id="speakers-select"' in html
    js = settings_js(make_client())
    assert "set_mic" in js and "set_speakers" in js and "mic_status" in js and "mic_level" in js
    assert "innerHTML" not in js  # tray text goes in as text only
    assert "settings_open" in js
    chat = make_client().get("/app/chat.js").text
    assert '"nomic"' in chat and '"no mic"' in chat


def test_page_has_backup_controls():
    html = make_client().get("/app/").text
    for needle in ('id="backup-now"', 'id="backup-auto"', 'id="backup-time"', 'id="backup-keep"', 'id="restore-confirm"'):
        assert needle in html
    js = settings_js(make_client())
    assert "/api/backups" in js
    assert "innerHTML" not in js


def test_page_has_service_details_readable_pickers_and_mic_volume():
    html = make_client().get("/app/").text
    for key in ("model", "embed", "database"):
        assert f'data-detail="{key}"' in html
    assert 'data-detail="voice"' not in html
    assert '<input type="range" id="mic-volume"' in html
    assert '<input type="range" id="speakers-volume"' in html
    assert html.index('id="mic-select"') < html.index('id="mic-volume"') < html.index('id="speakers-select"') < html.index('id="speakers-volume"')
    js = settings_js(make_client())
    assert "set_speakers_volume" in js
    assert "set_mic_volume" in js and "details" in js and "tuning" in js and "Normal level" in js
    assert "innerHTML" not in js
    css = make_client().get("/app/app.css").text
    assert "color-scheme: dark" in css and "appearance: none" in css and ".settings select option" in css


def test_app_page_has_speaker_line_and_voiceid_service_row():
    text = make_client().get("/app/").text
    assert 'id="speaker"' in text
    assert 'data-svc="voiceid"' in text
    assert 'data-detail="voiceid"' in text
    assert ">Voice ID<" in text


def test_page_has_weather_settings_and_chat_tool_note():
    html = make_client().get("/app/").text
    assert 'id="place-q"' in html and 'id="weather-error"' in html
    assert 'name="units"' not in html
    for name, first, second in (("temperature", "f", "c"), ("wind", "mph", "kmh")):
        assert html.index(f'name="{name}" value="{first}"') < html.index(f'name="{name}" value="{second}"')
    assert "toolnote" in make_client().get("/app/chat.js").text
    js = settings_js(make_client())
    assert "/api/settings/places" in js and "innerHTML" not in js


def test_page_has_her_lights():
    html = make_client().get("/app/").text
    assert 'data-mind="memory"' in html and 'data-mind="conscience"' in html
    assert html.index('src="mind.js"') < html.index('src="chat.js"') < html.index('src="app.js"')
    assert "innerHTML" not in make_client().get("/app/mind.js").text


def test_window_asks_about_page_files_each_time_it_opens():
    c = make_client()
    for path in ("/app/", "/app/status.js", "/app/app.css"):
        first = c.get(path)
        assert first.headers["cache-control"] == "no-cache", path
        again = c.get(path, headers={"If-None-Match": first.headers["etag"]})
        assert (again.status_code, again.content) == (304, b""), path
        assert again.headers["cache-control"] == "no-cache", path


def test_app_page_can_take_pictures():
    c = make_client()
    page = c.get("/app/").text
    for needle in ('id="file-add"', 'id="file-chips"', 'id="file-pick"'):
        assert needle in page
    assert page.index('src="files.js"') < page.index('src="chat.js"') < page.index('src="app.js"')
    assert c.get("/app/files.js").status_code == 200
    assert "Add a picture or document" in page and 'accept="image' not in page
    assert 'id="popup-document"' in page


def test_pictures_go_nowhere_but_to_friday():
    script = (FRONTEND / "app" / "files.js").read_text()
    assert "http:" not in script and "https:" not in script
    # The name of a file goes along for the window alone, never as a part of the address.
    assert script.count("file.name") == 1 and re.search(r'"X-File-Name": \w+\(file\.name\)', script)
    assert "innerHTML" not in script

CARDS = ["sound", "avatar", "backups", "weather", "colors", "voice", "system"]


def popup(html, name):
    return re.search(rf'<dialog id="popup-{name}".*?</dialog>', html, re.S).group(0)


def test_page_has_the_cards():
    html = make_client().get("/app/").text
    assert re.findall(r'data-card="(\w+)"', html) == CARDS
    assert 'id="cards-arrange"' in html and 'id="cards-standard"' in html


def test_rare_settings_are_in_popups():
    html = make_client().get("/app/").text
    inside = {"restore": ("backup-list", "restore-confirm", "restore-status"), "connection": ("server-local", "server-save"),
              "devices": ("device-list", "refused-list"), "services": ("restart-voice", "svc-error"), "home": ("place-q", "place-results")}
    for name, ids in inside.items():
        for one in ids:
            assert f'id="{one}"' in popup(html, name), (name, one)
    cards = re.sub(r"<dialog.*?</dialog>", "", html, flags=re.S)
    for one in ("backup-now", "backup-auto", "mic-volume", "speakers-volume", "mute-switch", "weather-home"):
        assert f'id="{one}"' in cards, one


def test_page_colors_have_names():
    c = make_client()
    css = c.get("/app/app.css").text
    rules = re.sub(r":root \{.*?\}", "", css, flags=re.S)
    for fixed in ("#2f4a7a", "#283042", "#14161c", "#1e222b", "#262b36", "#dfe3ea", "#9aa3b2", "#6f788a"):
        assert fixed not in rules, fixed
    for light in ("#98c379", "#e5c07b", "#e06c75"):  # these mean something: never the user's color
        assert light in rules, light
    html = c.get("/app/").text
    scripts = re.findall(r'<script src="([^"]+)"', html)
    assert scripts[0] == "theme.js" and html.index("theme.js") < html.index("<body>")
    assert 'id="color-tools"' in popup(html, "colors")


def test_page_has_the_avatar_card():
    html = make_client().get("/app/").text
    card = re.search(r'<section class="card" data-card="avatar">.*?</section>', html, re.S).group(0)
    assert re.search(r'<input type="file" id="avatar-pick" accept="\.vrm"', card)
    for name in ("avatar-choose", "avatar-saved", "view-save", "view-reset"):
        assert f'id="{name}"' in card, name
    assert re.search(r'id="idle" min="0" max="100"', card) and re.search(r'id="mouth" min="50" max="300" step="10"', card)
    assert 'id="avatar-list"' in popup(html, "avatars")


def test_motion_module_is_served():
    c = make_client()
    assert 'from "./motion.js"' in c.get("/app/avatar.js").text
    assert "export class Motion" in c.get("/app/motion.js").text
