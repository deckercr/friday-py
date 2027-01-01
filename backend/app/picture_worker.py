"""Redraws one picture: the file on stdin, on stdout its new width and height
(two little-endian uint32) and a PNG. Run by pictures.py as its own process, and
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


def redraw(data: bytes) -> tuple[int, int, bytes]:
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
        picture = picture.convert("RGBA" if picture.has_transparency_data else "RGB")
        size = fitting(*picture.size)
        if size != picture.size:
            picture = picture.resize(size, Image.Resampling.LANCZOS)
        clean = Image.new("RGB", (padded(size[0]), padded(size[1])), "white")
        clean.paste(picture, (0, 0), picture if picture.mode == "RGBA" else None)
    out = io.BytesIO()
    clean.save(out, "PNG")
    return *clean.size, out.getvalue()


def main() -> int:
    try:
        lock_down()
        load_readers()
        shut_out_files()
    except Exception:
        return NOT_LOCKED
    data = sys.stdin.buffer.read()
    try:
        width, height, png = redraw(data)
    except Exception as problem:
        too_big = isinstance(problem, MemoryError) or type(problem).__name__.startswith("DecompressionBomb")
        return TOO_BIG if too_big else NO_PICTURE
    sys.stdout.buffer.write(struct.pack("<II", width, height) + png)
    sys.stdout.buffer.flush()
    return 0


if __name__ == "__main__":
    sys.exit(main())
