"""Redraws one picture: the file on stdin, on stdout its new width and height
(two little-endian uint32) and a PNG. Started with "screen" it adds close-ups:
first how many columns and rows of them (1 and 1: none), then the whole and each
close-up as width, height, length (uint32 each) and a PNG. Run by pictures.py as its own process, and
on its own: of Friday's it imports only the locks. Whatever a broken or hostile file
does to the libraries that read it stays in here, without a network, without any
file and without anything secret."""
import io
import os
import struct
import sys
import warnings

sys.path.append(os.path.dirname(os.path.abspath(__file__)))  # started with -I
from locked import lock_down, shut_out_files  # noqa: E402

MAX_SIDE = 1600
SEEN_PIXELS = 1024 * 1024  # as in pictures.py
STEP = 32  # her picture reader works in squares of this many pixels
MAX_PIXELS = 80_000_000
OVERLAP = 64  # of two close-ups, so that no line of text is cut in both
SHARP = 0.9  # a close-up, or a whole screen without any, keeps this much of its size
FORMATS = ["JPEG", "PNG", "WEBP", "GIF", "BMP", "TIFF", "HEIF", "AVIF"]  # Pillow opens MPO as a JPEG
NO_PICTURE, TOO_BIG, NOT_LOCKED = 2, 3, 4


def load_readers() -> None:
    """Everything that reads pictures, while files can still be opened."""
    import pillow_heif
    from PIL import Image, ImageOps  # noqa: F401

    pillow_heif.register_heif_opener()
    Image.init()


def padded(side: int) -> int:
    return -(-side // STEP) * STEP


def fitting(width: int, height: int) -> tuple[int, int]:
    """The size to draw it at: its own, or as large as is still seen whole."""
    scale = min(1.0, MAX_SIDE / max(width, height), (SEEN_PIXELS / (width * height)) ** 0.5)
    while True:
        size = max(1, round(width * scale)), max(1, round(height * scale))
        if padded(size[0]) * padded(size[1]) <= SEEN_PIXELS:
            return size
        scale *= 0.995


def cut(length: int, parts: int) -> list[tuple[int, int]]:
    """Where each part of a side begins and ends."""
    half = OVERLAP // 2
    return [(max(0, length * k // parts - half), min(length, length * (k + 1) // parts + half)) for k in range(parts)]


def grid(width: int, height: int) -> tuple[int, int]:
    """Columns and rows of close-ups: the fewest in which small print stays readable."""
    for columns, rows in ((1, 1), (2, 1), (1, 2)):
        piece = max(b - a for a, b in cut(width, columns)), max(b - a for a, b in cut(height, rows))
        if fitting(*piece)[0] >= SHARP * piece[0]:
            return columns, rows
    return 2, 2


WHERE = {(1, 1): (), (2, 1): ("left half", "right half"), (1, 2): ("top half", "bottom half"),
         (2, 2): ("top left", "top right", "bottom left", "bottom right")}


def tiles(width: int, height: int) -> list[tuple[str, tuple[int, int, int, int]]]:
    """The close-ups of a screen of this size: where each is, and its box."""
    columns, rows = grid(width, height)
    boxes = [(left, top, right, bottom) for top, bottom in cut(height, rows) for left, right in cut(width, columns)]
    return list(zip(WHERE[columns, rows], boxes))


def opened(data: bytes):
    """The picture, upright."""
    from PIL import Image, ImageOps

    Image.MAX_IMAGE_PIXELS = MAX_PIXELS
    warnings.simplefilter("error", Image.DecompressionBombWarning)
    with Image.open(io.BytesIO(data), formats=FORMATS) as picture:
        picture.load()
        try:
            picture = ImageOps.exif_transpose(picture)
        except Exception:
            pass  # a damaged note of which way is up: as it is, then
        if picture.mode.startswith("I;16"):
            picture = picture.point(lambda value: value * (1 / 256)).convert("L")
        return picture.convert("RGBA" if picture.has_transparency_data else "RGB")


def drawn(picture, **how) -> tuple[int, int, bytes]:
    """On white, small enough to be seen whole."""
    from PIL import Image

    size = fitting(*picture.size)
    if size != picture.size:
        picture = picture.resize(size, Image.Resampling.LANCZOS)
    clean = Image.new("RGB", (padded(size[0]), padded(size[1])), "white")
    clean.paste(picture, (0, 0), picture if picture.mode == "RGBA" else None)
    out = io.BytesIO()
    clean.save(out, "PNG", **how)
    return *clean.size, out.getvalue()


def redraw(data: bytes) -> bytes:
    width, height, png = drawn(opened(data))
    return struct.pack("<II", width, height) + png


def redraw_screen(data: bytes) -> bytes:
    screen = opened(data)
    answer = [struct.pack("<II", *grid(*screen.size))]
    for picture in (screen, *(screen.crop(box) for _, box in tiles(*screen.size))):
        width, height, png = drawn(picture, compress_level=1)  # somebody is waiting for it
        answer.append(struct.pack("<III", width, height, len(png)) + png)
    return b"".join(answer)


def main() -> int:
    try:
        lock_down()
        load_readers()
        shut_out_files()
    except Exception:
        return NOT_LOCKED
    data = sys.stdin.buffer.read()
    try:
        answer = (redraw_screen if sys.argv[1:] == ["screen"] else redraw)(data)
    except Exception as problem:
        too_big = isinstance(problem, MemoryError) or type(problem).__name__.startswith("DecompressionBomb")
        return TOO_BIG if too_big else NO_PICTURE
    sys.stdout.buffer.write(answer)
    sys.stdout.buffer.flush()
    return 0


if __name__ == "__main__":
    sys.exit(main())
