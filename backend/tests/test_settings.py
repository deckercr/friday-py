import json

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.settings import Settings, settings_router

D = {"voice": "sovits", "speed": 0.9, "home": None, "units": "imperial"}


def test_defaults_without_a_file(tmp_path):
    assert Settings(tmp_path / "s.json").get() == D


def test_update_saves_and_reloads(tmp_path):
    path = tmp_path / "s.json"
    assert Settings(path).update({**D, "voice": "piper", "speed": 1.25}) == {**D, "voice": "piper", "speed": 1.25}
    assert Settings(path).get() == {**D, "voice": "piper", "speed": 1.25}
    assert Settings(path).update({"speed": 0.7}) == {**D, "voice": "piper", "speed": 0.7}
    assert [p.name for p in tmp_path.iterdir()] == ["s.json"]


@pytest.mark.parametrize("speed", [0.7, 0.95, 1.3])
def test_accepts_speeds_on_the_step(tmp_path, speed):
    path = tmp_path / "s.json"
    assert Settings(path).update({"speed": speed})["speed"] == speed
    assert Settings(path).get()["speed"] == speed


def test_rejects_unknown_voice(tmp_path):
    settings = Settings(tmp_path / "s.json")
    with pytest.raises(ValueError):
        settings.update({"voice": "robot"})
    assert settings.get()["voice"] == "sovits"


@pytest.mark.parametrize("speed", [0.65, 1.35, 0.93, 0.4, 0.5, 1.5, 1.6, "fast", True, None])
def test_rejects_speed_out_of_range_or_off_step(tmp_path, speed):
    settings = Settings(tmp_path / "s.json")
    with pytest.raises(ValueError):
        settings.update({"speed": speed})
    assert settings.get()["speed"] == 0.9


def test_rejects_unknown_keys(tmp_path):
    with pytest.raises(ValueError):
        Settings(tmp_path / "s.json").update({"colour": "red"})


def test_broken_settings_file_gives_defaults(tmp_path):
    path = tmp_path / "s.json"
    path.write_text("{not json")
    assert Settings(path).get() == D
    path.write_text(json.dumps({"voice": "robot", "speed": 7}))
    assert Settings(path).get() == D
    path.write_text("[1]")
    assert Settings(path).get() == D


def test_settings_routes_get_and_put(tmp_path):
    app = FastAPI()
    app.include_router(settings_router(Settings(tmp_path / "s.json")))
    client = TestClient(app)
    assert client.get("/api/settings").json() == D
    response = client.put("/api/settings", json={**D, "voice": "piper", "speed": 1.1})
    assert response.status_code == 200 and response.json() == {**D, "voice": "piper", "speed": 1.1}
    bad = client.put("/api/settings", json={"speed": 0.93})
    assert bad.status_code == 400
    assert client.get("/api/settings").json() == {**D, "voice": "piper", "speed": 1.1}
    assert client.put("/api/settings", json=[1]).status_code == 400


HOME = {"name": "Chicago, Illinois, United States", "latitude": 41.85, "longitude": -87.65}


def test_home_and_units_save(tmp_path):
    path = tmp_path / "s.json"
    out = Settings(path).update({"home": HOME, "units": "metric"})
    assert out["home"] == HOME and out["units"] == "metric"
    assert Settings(path).get()["home"] == HOME
    assert Settings(path).update({"home": None})["home"] is None


@pytest.mark.parametrize("home", [
    {"name": "", "latitude": 1, "longitude": 1},
    {"name": "x" * 121, "latitude": 1, "longitude": 1},
    {"name": "A", "latitude": 91, "longitude": 1},
    {"name": "A", "latitude": 1, "longitude": -181},
    {"name": "A", "latitude": 1},
    {"name": "A", "latitude": 1, "longitude": 1, "extra": 2},
    {"name": "A", "latitude": "1", "longitude": 1},
    {"name": "A", "latitude": True, "longitude": 1},
    "home", 5,
])
def test_rejects_bad_home(tmp_path, home):
    with pytest.raises(ValueError):
        Settings(tmp_path / "s.json").update({"home": home})


@pytest.mark.parametrize("units", ["kelvin", None, 1])
def test_rejects_bad_units(tmp_path, units):
    with pytest.raises(ValueError):
        Settings(tmp_path / "s.json").update({"units": units})


def _places_client(tmp_path, places):
    app = FastAPI()
    app.include_router(settings_router(Settings(tmp_path / "s.json"), places=places))
    return TestClient(app)


def test_places_route(tmp_path):
    found = [{"name": "Paris, France", "latitude": 48.85, "longitude": 2.35}]
    seen = []

    def places(q):
        seen.append(q)
        return found

    client = _places_client(tmp_path, places)
    assert client.get("/api/settings/places", params={"q": "  Paris "}).json() == {"places": found}
    assert seen == ["Paris"]
    assert client.get("/api/settings/places", params={"q": "a"}).status_code == 400
    assert client.get("/api/settings/places", params={"q": "x" * 101}).status_code == 400
    assert client.get("/api/settings/places").status_code == 400


def test_places_route_failure_and_missing(tmp_path):
    def boom(q):
        raise RuntimeError("down")

    bad = _places_client(tmp_path, boom).get("/api/settings/places", params={"q": "Paris"})
    assert bad.status_code == 502 and bad.json() == {"detail": "The place search didn't answer."}
    none = _places_client(tmp_path, None).get("/api/settings/places", params={"q": "Paris"})
    assert none.status_code == 503
