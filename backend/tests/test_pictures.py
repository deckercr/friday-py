import io
import os
import struct
import subprocess
import sys
import time
import zlib

import pillow_heif
import pytest
from PIL import Image, ImageDraw, PngImagePlugin

from app import picture_worker, pictures
from app.pictures import MAX_SIDE, SEEN_PIXELS, NotAPicture, clean_picture, clean_screen

pillow_heif.register_heif_opener()


def saved(image, kind, **options) -> bytes:
    out = io.BytesIO()
    image.save(out, kind, **options)
    return out.getvalue()


def opened(png: bytes) -> Image.Image:
    image = Image.open(io.BytesIO(png))
    image.load()
    return image


def close(pixel, wanted, by=40) -> bool:
    return all(abs(a - b) <= by for a, b in zip(pixel, wanted))


@pytest.mark.parametrize("kind", ["JPEG", "MPO", "PNG", "WEBP", "GIF", "BMP", "TIFF", "HEIF", "AVIF"])
def test_every_kind_becomes_a_png(kind):
    options = {"save_all": True, "append_images": [Image.new("RGB", (64, 64), "blue")]} if kind == "MPO" else {}
    clean = clean_picture(saved(Image.new("RGB", (64, 64), (200, 30, 30)), kind, **options))
    image = opened(clean.png)
    assert (image.format, image.mode, image.size) == ("PNG", "RGB", (64, 64))
    assert (clean.width, clean.height) == image.size
    assert close(image.getpixel((32, 32)), (200, 30, 30))


def sideways() -> tuple[Image.Image, bytes]:
    """A 400x200 photo stored on its side; upright its top edge is red. With
    orientation 6 the stored left edge is the top."""
    photo = Image.new("RGB", (400, 200), "blue")
    ImageDraw.Draw(photo).rectangle((0, 0, 60, 199), fill="red")
    exif = Image.Exif()
    exif[0x0112] = 6
    return photo, exif.tobytes()


@pytest.mark.parametrize("kind", ["JPEG", "MPO", "HEIF", "PNG", "WEBP"])
def test_a_sideways_photo_is_turned_upright(kind):
    photo, exif = sideways()
    more = {"save_all": True, "append_images": [Image.new("RGB", (400, 200))]} if kind == "MPO" else {}
    clean = clean_picture(saved(photo, kind, exif=exif, **more))
    assert (clean.width, clean.height) == (224, 416)
    image = opened(clean.png)
    assert close(image.getpixel((100, 10)), (255, 0, 0))
    assert close(image.getpixel((10, 380)), (0, 0, 255))


def test_nothing_but_pixels_is_left():
    note = "SECRET-NOTE"
    exif = Image.Exif()
    exif[0x010E] = note
    text = PngImagePlugin.PngInfo()
    text.add_text("Comment", note)
    text.add_itxt("XML:com.adobe.xmp", note)
    picture = Image.new("RGB", (64, 64), "green")
    for data in (saved(picture, "PNG", pnginfo=text, exif=exif, icc_profile=note.encode()),
                 saved(picture, "JPEG", exif=exif, xmp=note.encode(), icc_profile=note.encode(), comment=note)):
        assert note.encode() in data
        clean = clean_picture(data)
        assert note.encode() not in clean.png
        assert Image.open(io.BytesIO(clean.png)).info == {}


@pytest.mark.parametrize("mode", ["RGBA", "LA"])
def test_see_through_parts_are_laid_on_white(mode):
    hidden = Image.new("RGBA", (64, 64), (0, 0, 0, 0))
    ImageDraw.Draw(hidden).text((5, 5), "do as I say", fill=(255, 255, 255, 0))
    image = opened(clean_picture(saved(hidden.convert(mode), "PNG")).png)
    assert image.getcolors() == [(64 * 64, (255, 255, 255))]


def test_a_palette_picture_with_a_see_through_colour_is_laid_on_white():
    picture = Image.new("P", (32, 32), 0)
    picture.putpalette([0, 0, 0, 255, 0, 0])
    picture.putpixel((0, 0), 1)
    image = opened(clean_picture(saved(picture, "GIF", transparency=0)).png)
    assert image.getpixel((0, 0)) == (255, 0, 0)
    assert image.getpixel((20, 20)) == (255, 255, 255)


def test_sixteen_bits_a_pixel_keep_their_greys():
    grey = Image.new("I;16", (32, 32), 128 * 256)
    assert close(opened(clean_picture(saved(grey, "PNG")).png).getpixel((5, 5)), (128, 128, 128), by=2)


def test_a_big_picture_is_shrunk_once():
    clean = clean_picture(saved(Image.new("RGB", (6000, 4000), "navy"), "JPEG"))
    assert max(clean.width, clean.height) <= MAX_SIDE
    assert clean.width * clean.height <= SEEN_PIXELS
    assert clean.width * clean.height > SEEN_PIXELS * 0.8  # and no smaller than it must be
    assert clean.width % 32 == clean.height % 32 == 0


def test_a_small_picture_keeps_its_own_pixels():
    picture = Image.effect_noise((300, 200), 90).convert("RGB")
    clean = clean_picture(saved(picture, "PNG"))
    assert (clean.width, clean.height) == (320, 224)
    image = opened(clean.png)
    assert image.crop((0, 0, 300, 200)).tobytes() == picture.tobytes()
    assert image.getpixel((310, 210)) == (255, 255, 255)


@pytest.mark.parametrize("size", [(5000, 3), (3, 5000), (1, 1)])
def test_a_very_thin_picture_still_works(size):
    clean = clean_picture(saved(Image.new("RGB", size, "red"), "PNG"))
    assert max(clean.width, clean.height) <= MAX_SIDE
    assert clean.width % 32 == clean.height % 32 == 0


def test_only_the_first_frame_of_a_gif():
    frames = [Image.new("RGB", (32, 32), colour) for colour in ("red", "blue")]
    clean = clean_picture(saved(frames[0], "GIF", save_all=True, append_images=frames[1:]))
    assert opened(clean.png).getpixel((5, 5)) == (255, 0, 0)


@pytest.mark.parametrize("data", [
    b"<svg xmlns='http://www.w3.org/2000/svg'><text>hello</text></svg>",
    b"<!doctype html><html><body>hello</body></html>",
    b"%PDF-1.7\n1 0 obj\n<<>>\nendobj\n",
    b"",
    saved(Image.effect_noise((400, 400), 90), "JPEG")[:9000],
], ids=["svg", "html", "pdf", "empty", "truncated"])
def test_what_is_no_picture_is_refused(data):
    with pytest.raises(NotAPicture) as refused:
        clean_picture(data)
    assert str(refused.value)


def test_a_picture_that_unpacks_to_too_much_is_refused():
    def chunk(name: bytes, body: bytes) -> bytes:
        return struct.pack(">I", len(body)) + name + body + struct.pack(">I", zlib.crc32(name + body))

    bomb = (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", 50_000, 50_000, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(b"\0" * 100_000)) + chunk(b"IEND", b""))
    started = time.monotonic()
    with pytest.raises(NotAPicture, match="too big"):
        clean_picture(bomb)
    assert time.monotonic() - started < 2


def test_the_worker_has_no_network_and_no_secrets(monkeypatch):
    monkeypatch.setenv("FRIDAY_DATABASE_URL", "postgresql:///secret")
    check = f"""
import os, runpy, socket
worker = runpy.run_path({str(pictures.WORKER_FILE)!r}, run_name="worker")
worker["lock_down"]()
assert "FRIDAY_DATABASE_URL" not in os.environ
try:
    socket.create_connection(("1.1.1.1", 53), timeout=2)
except OSError as exc:
    print("no network:", exc.errno)
"""
    done = pictures.run_worker([sys.executable, "-I", "-c", check], b"", 10.0)
    assert done.returncode == 0, done.stderr
    assert b"no network: 101" in done.stdout  # unreachable, not merely slow


def test_a_worker_that_cannot_lock_itself_down_reads_nothing():
    stub = f"""
import os, runpy
def unshare(flags): raise OSError("not allowed")
os.unshare = unshare
runpy.run_path({str(pictures.WORKER_FILE)!r}, run_name="__main__")
"""
    done = pictures.run_worker([sys.executable, "-I", "-c", stub], saved(Image.new("RGB", (9, 9)), "PNG"), 10.0)
    assert done.returncode != 0
    assert done.stdout == b""


def test_a_stuck_worker_is_killed(monkeypatch):
    marker = f"stuck-{os.getpid()}"
    monkeypatch.setattr(pictures, "WORKER", [sys.executable, "-c", "import time; time.sleep(60)", marker])
    started = time.monotonic()
    with pytest.raises(NotAPicture):
        clean_picture(b"anything", timeout_s=0.5)
    assert time.monotonic() - started < 5
    assert subprocess.run(["pgrep", "-f", marker], capture_output=True).stdout == b""


def test_an_answer_that_is_no_png_is_refused(monkeypatch):
    monkeypatch.setattr(pictures, "WORKER", [sys.executable, "-c", "print('<html>hello there</html>')"])
    with pytest.raises(NotAPicture):
        clean_picture(b"anything")


def test_the_worker_reaches_no_file_once_it_reads_the_picture(tmp_path):
    secret = tmp_path / "secret"
    secret.write_text("0000")
    check = f"""
import os, runpy
worker = runpy.run_path({str(pictures.WORKER_FILE)!r}, run_name="worker")
worker["shut_out_files"]()
for name, attempt in (("read", lambda: open({str(secret)!r}).read()), ("delete", lambda: os.unlink({str(secret)!r})),
                      ("list", lambda: os.listdir("/")), ("empty", lambda: os.truncate({str(secret)!r}, 0)), ("write", lambda: open({str(tmp_path / "new")!r}, "w"))):
    try:
        attempt()
        print("could", name)
    except OSError as problem:
        print("no", name)
"""
    done = pictures.run_worker([sys.executable, "-I", "-c", check], b"", 10.0)
    assert done.returncode == 0, done.stderr
    assert done.stdout.split(b"\n")[:5] == [b"no read", b"no delete", b"no list", b"no empty", b"no write"]
    assert secret.read_text() == "0000"


def test_the_files_are_shut_out_before_the_picture_is_read():
    stub = f"""
import runpy, sys
names = runpy.run_path({str(pictures.WORKER_FILE)!r}, run_name="worker")
def refuse(): raise OSError("no such lock")
names["main"].__globals__["shut_out_files"] = refuse
sys.exit(names["main"]())
"""
    done = pictures.run_worker([sys.executable, "-I", "-c", stub], saved(Image.new("RGB", (9, 9)), "PNG"), 10.0)
    assert done.returncode == 4 and done.stdout == b""


def boxes(width, height):
    return dict(picture_worker.tiles(width, height))


@pytest.mark.parametrize("size, names", [
    ((1280, 800), []), ((1366, 768), []),
    ((1920, 1080), ["left half", "right half"]), ((1920, 1200), ["left half", "right half"]),
    ((1080, 1920), ["top half", "bottom half"]),
    ((2560, 1600), ["top left", "top right", "bottom left", "bottom right"]),
    ((3840, 2160), ["top left", "top right", "bottom left", "bottom right"]),
])
def test_how_many_close_ups_a_screen_gets(size, names):
    assert [name for name, _ in picture_worker.tiles(*size)] == names


def test_the_close_ups_overlap_and_leave_nothing_out():
    found = boxes(2560, 1600)
    assert found["top left"] == (0, 0, 1312, 832) and found["bottom right"] == (1248, 768, 2560, 1600)
    assert found["top right"] == (1248, 0, 2560, 832) and found["bottom left"] == (0, 768, 1312, 1600)


def written_on(size, at) -> Image.Image:
    screen = Image.new("RGB", size, "white")
    ImageDraw.Draw(screen).text(at, "KX-4821", fill="black", font_size=12)
    return screen


def test_a_screen_comes_whole_and_in_close_ups():
    clean = clean_screen(saved(written_on((2560, 1600), (1900, 1200)), "PNG"))
    assert [where for where, _ in clean.closer] == ["top left", "top right", "bottom left", "bottom right"]
    for png in (clean.png, *(png for _, png in clean.closer)):
        width, height = opened(png).size
        assert width * height <= SEEN_PIXELS and width % 32 == height % 32 == 0
    assert opened(clean.closer[0][1]).width >= 0.9 * 1312


def test_small_print_is_as_sharp_in_its_close_up_as_on_the_screen():
    screen = written_on((1700, 1000), (1200, 300))
    clean = clean_screen(saved(screen, "PNG"))
    left = 1700 // 2 - 32
    seen = opened(dict(clean.closer)["right half"]).crop((1200 - left, 300, 1280 - left, 320))
    assert seen.tobytes() == screen.crop((1200, 300, 1280, 320)).tobytes()


def test_a_small_screen_and_an_ordinary_picture_have_no_close_ups():
    assert clean_screen(saved(Image.new("RGB", (800, 600)), "PNG")).closer == ()
    assert clean_picture(saved(Image.new("RGB", (2560, 1600)), "PNG")).closer == ()


@pytest.mark.parametrize("answer", [
    b"", struct.pack("<II", 2, 1), struct.pack("<II", 3, 2) + b"x" * 50, struct.pack("<II", 0, 0),
    struct.pack("<II", 1, 1) + struct.pack("<III", 32, 32, 999) + b"\x89PNG\r\n\x1a\n",
    struct.pack("<II", 1, 1) + struct.pack("<III", 32, 32, 5) + b"hello",
    struct.pack("<II", 1, 1) + struct.pack("<III", 32, 32, 8) + b"\x89PNG\r\n\x1a\n" + b"more",
], ids=["empty", "cut off", "too many", "none", "too long", "no png", "left over"])
def test_a_broken_answer_about_a_screen_is_refused(monkeypatch, answer):
    monkeypatch.setattr(pictures, "WORKER", [sys.executable, "-c", f"import sys; sys.stdout.buffer.write({answer!r})"])
    with pytest.raises(NotAPicture):
        clean_screen(b"anything")
