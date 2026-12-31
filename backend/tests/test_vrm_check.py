import pytest

from app.vrm_check import NotAnAvatar, check_vrm
from tests.vrm_files import chunk, make_vrm, pack


def check(tmp_path, data):
    path = tmp_path / "x.vrm"
    path.write_bytes(data)
    check_vrm(path)


@pytest.mark.parametrize("vrm1", [False, True])
def test_both_kinds_of_avatar_pass(tmp_path, vrm1):
    check(tmp_path, make_vrm(vrm1))
    check(tmp_path, make_vrm(vrm1, images=[{"uri": "data:image/png;base64,AAAA"}, {"bufferView": 0}]))


@pytest.mark.parametrize("data", [
    b"", b"glTF", b"\x89PNG\r\n\x1a\n" + b"\0" * 100, make_vrm()[:-5], make_vrm() + b"more", pack(b"{}", total=20),
    pack(b"{not json"), pack(b"\xff\xfe"), pack(b"[1]"), pack(b"[" * 100_000), pack(b'{"a":' * 100_000), pack(b"{}"),
    make_vrm(extensions={}), make_vrm(extensions=[]), make_vrm(extensions={"VRM": 3}), make_vrm(extensions={"VRM": {"humanoid": {"humanBones": [3]}}}),
    make_vrm(bones=("hips", "leftHand")), make_vrm(bones=("hips", "head")), make_vrm(True, bones=("head",)), make_vrm(nodes=[]),
    b"glTF" + make_vrm()[4:12] + b"\xff\xff\xff\xffJSON" + make_vrm()[20:],
], ids=range(21))
def test_anything_else_is_refused(tmp_path, data):
    with pytest.raises(NotAnAvatar):
        check(tmp_path, data)


@pytest.mark.parametrize("uri", ["https://x.test/a.png", "//x.test/a", "a.bin", "file:///etc/passwd", " data:x", "", "data:x/../../status", "data:a\nb,c", "data:a,b\u2028c", None, ["https://x.test"]])
@pytest.mark.parametrize("vrm1", [False, True])
def test_a_file_that_would_fetch_something_is_refused(tmp_path, uri, vrm1):
    for changes in ({"images": [{"uri": uri}]}, {"buffers": [{"byteLength": 8, "uri": uri}]},
                    {"textures": [{"extensions": {"X_other": {"deep": [{"uri": uri}]}}}]}):
        with pytest.raises(NotAnAvatar, match="outside"):
            check(tmp_path, make_vrm(vrm1, **changes))


@pytest.mark.parametrize("more", [chunk(b"JSON", b'{"images": [{"uri": "https://x.test/a"}]}   '), chunk(b"BIN\0", b"1234"), chunk(b"MORE", b"1234"), b"1234",
                                  b"\x04\0\0\0JSON12"], ids=range(5))
def test_only_one_description_and_one_body(tmp_path, more):
    """A loader reads the last description there is, not the first."""
    with pytest.raises(NotAnAvatar):
        check(tmp_path, make_vrm(more=more))
