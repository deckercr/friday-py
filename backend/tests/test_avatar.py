from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.avatar import avatar_router

GLB_BYTES = b"glTF\x02\x00\x00\x00rest"


def make_client(path):
    app = FastAPI()
    app.include_router(avatar_router(path))
    return TestClient(app)


def test_avatar_is_served(tmp_path):
    path = tmp_path / "friday.vrm"
    path.write_bytes(GLB_BYTES)
    response = make_client(path).get("/api/avatar")
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("model/gltf-binary")
    assert response.content == GLB_BYTES


def test_avatar_missing_is_404(tmp_path):
    response = make_client(tmp_path / "friday.vrm").get("/api/avatar")
    assert response.status_code == 404


def test_avatar_appears_without_restart(tmp_path):
    path = tmp_path / "friday.vrm"
    client = make_client(path)
    assert client.get("/api/avatar").status_code == 404
    path.write_bytes(GLB_BYTES)
    response = client.get("/api/avatar")
    assert response.status_code == 200
    assert response.content == GLB_BYTES
