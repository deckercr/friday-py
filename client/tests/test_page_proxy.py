import http.client
import json

import pytest

import pairing
from page_proxy import PageProxy
from tests.conftest import KEY


@pytest.fixture
def proxy(mindforge):
    made = PageProxy(port=0, target_port=mindforge.port)
    made.target = lambda: "127.0.0.1"
    made.start()
    yield made
    made.stop()


def ask(proxy, path, method="GET", body=None, **headers):
    host = proxy.origin.removeprefix("http://")
    connection = http.client.HTTPConnection(host, timeout=10)
    connection.request(method, path, body=body, headers={k.replace("_", "-"): v for k, v in headers.items()})
    response = connection.getresponse()
    data = response.read()
    connection.close()
    return response, data


def test_the_page_comes_from_mindforge_with_the_key_added(proxy, mindforge):
    mindforge.body = bytes(range(256)) * 8192  # 2 MB, like a piece of the avatar
    response, data = ask(proxy, "/app/?feed=1", Cookie="secret=1")
    assert response.status == 200 and data == mindforge.body and response.getheader("ETag") == '"v1"'
    method, path, headers, _ = mindforge.asked[0]
    assert path == "/app/?feed=1" and headers["Authorization"] == f"Bearer {KEY}" and "Cookie" not in headers
    assert KEY not in str(response.getheaders())


def test_an_unchanged_avatar_is_not_sent_again(proxy):
    response, data = ask(proxy, "/api/avatar", If_None_Match='"v1"')
    assert response.status == 304 and data == b""


def test_changes_only_from_fridays_own_page(proxy, mindforge):
    for headers in ({}, {"Origin": "http://evil.example"}, {"Origin": "null"}):
        assert ask(proxy, "/api/backups/x/restore", "POST", b"{}", **headers)[0].status == 403
    assert mindforge.asked == []
    response, _ = ask(proxy, "/api/settings", "PUT", b'{"speed": 1}', Origin=proxy.origin, Content_Type="application/json")
    assert response.status == 200
    assert mindforge.asked[0][0] == "PUT" and mindforge.asked[0][3] == b'{"speed": 1}'


def test_another_name_for_this_laptop_is_refused(proxy, mindforge):
    assert ask(proxy, "/api/status", Host="evil.example")[0].status == 403
    assert mindforge.asked == []


@pytest.mark.parametrize("path", ["/", "/ws/session", "/main.js"])
def test_only_the_page_and_its_api(proxy, mindforge, path):
    assert ask(proxy, path)[0].status == 404
    assert mindforge.asked == []


def test_mindforge_out_of_reach_shows_a_page_that_retries(proxy):
    proxy._target_port = 1
    response, data = ask(proxy, "/app/")
    assert response.status == 502 and b'http-equiv="refresh"' in data and b"tray menu" in data
    response, data = ask(proxy, "/api/status")
    assert response.status == 502 and "answering" in json.loads(data)["detail"]


def test_not_paired_and_a_refused_key_say_what_to_do(proxy, mindforge):
    mindforge.key = "another"
    assert b"pair.py" in ask(proxy, "/app/")[1]
    pairing.PAIRING_PATH.unlink()
    assert b"pair.py" in ask(proxy, "/app/")[1]


def test_a_fake_mindforge_never_reaches_the_window(proxy, impostor):
    proxy._target_port = impostor.port
    assert ask(proxy, "/app/")[0].status == 502
    assert impostor.asked == []


def test_a_taken_port_falls_back(proxy):
    port = int(proxy.origin.rsplit(":", 1)[1])
    other = PageProxy(port=port)
    assert other.origin != proxy.origin
    other._server.server_close()


@pytest.mark.parametrize("path", ["/api/devices/new-key", "/api/devices/new-key/", "/api/devices/new-key?x=1",
                                  "/api/devices/%6eew-key", "/api/devices%2Fnew-key", "/%61pi/devices/new-key",
                                  "/api/devices/new-key#x", "/api/devices/new-key#x?y=1", "/api/devices/new-key/#"])
def test_the_page_can_never_get_a_key(proxy, mindforge, path):
    assert ask(proxy, path, "POST", b"", Origin=proxy.origin)[0].status in (403, 404)
    assert mindforge.asked == []


def test_the_tray_asks_for_itself(proxy, mindforge):
    assert proxy.fetch("POST", "/api/heat-warning", {"temp_c": 88}) == mindforge.body
    assert mindforge.asked[0][:2] == ("POST", "/api/heat-warning") and mindforge.asked[0][3] == b'{"temp_c": 88}'
    mindforge.key = "another"
    with pytest.raises(ValueError):
        proxy.fetch("GET", "/api/status")


MB = 1024 * 1024


def test_a_picture_may_be_big(proxy, mindforge):
    response, _ = ask(proxy, "/api/files", "POST", b"x" * 20 * MB, Origin=proxy.origin)
    assert response.status == 200 and len(mindforge.asked[0][3]) == 20 * MB


@pytest.mark.parametrize("path, size", [("/api/files", 26), ("/api/settings", 2), ("/api/files/../settings", 2),
                                        ("/api/files/", 2), ("/api/files?x=1", 2), ("/api/files/abc", 2)])
def test_nothing_else_may(proxy, mindforge, path, size):
    try:
        response, data = ask(proxy, path, "POST", b"x" * size * MB, Origin=proxy.origin)
        assert response.status == 413
        assert path != "/api/files" or b"25 MB is the most" in data
    except (BrokenPipeError, ConnectionResetError):
        pass  # it hung up without reading it all
    assert mindforge.asked == []


def test_a_picture_is_removed_only_from_fridays_own_page(proxy, mindforge):
    for headers in ({}, {"Origin": "http://evil.example"}):
        assert ask(proxy, "/api/files/abc", "DELETE", **headers)[0].status == 403
    assert mindforge.asked == []
    assert ask(proxy, "/api/files/abc", "DELETE", Origin=proxy.origin)[0].status == 200
    assert mindforge.asked[0][:2] == ("DELETE", "/api/files/abc")
