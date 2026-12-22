import json

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.settings import Settings, settings_router


def test_defaults_without_a_file(tmp_path):
    assert Settings(tmp_path / "s.json").get() == {"voice": "sovits", "speed": 0.9}


def test_update_saves_and_reloads(tmp_path):
    path = tmp_path / "s.json"
    assert Settings(path).update({"voice": "piper", "speed": 1.25}) == {"voice": "piper", "speed": 1.25}
    assert Settings(path).get() == {"voice": "piper", "speed": 1.25}
    assert Settings(path).update({"speed": 0.7}) == {"voice": "piper", "speed": 0.7}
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
    assert Settings(path).get() == {"voice": "sovits", "speed": 0.9}
    path.write_text(json.dumps({"voice": "robot", "speed": 7}))
    assert Settings(path).get() == {"voice": "sovits", "speed": 0.9}
    path.write_text("[1]")
    assert Settings(path).get() == {"voice": "sovits", "speed": 0.9}


def test_settings_routes_get_and_put(tmp_path):
    app = FastAPI()
    app.include_router(settings_router(Settings(tmp_path / "s.json")))
    client = TestClient(app)
    assert client.get("/api/settings").json() == {"voice": "sovits", "speed": 0.9}
    response = client.put("/api/settings", json={"voice": "piper", "speed": 1.1})
    assert response.status_code == 200 and response.json() == {"voice": "piper", "speed": 1.1}
    bad = client.put("/api/settings", json={"speed": 0.93})
    assert bad.status_code == 400
    assert client.get("/api/settings").json() == {"voice": "piper", "speed": 1.1}
    assert client.put("/api/settings", json=[1]).status_code == 400
