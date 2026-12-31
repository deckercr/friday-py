"""Redraws one picture: the file on stdin, on stdout its new width and height
(two little-endian uint32) and a PNG. Run by pictures.py as its own process, and
on its own: it imports nothing of Friday's. Whatever a broken or hostile file
does to the libraries that read it stays in here, without a network, without any
file and without anything secret."""
import ctypes
import io
import os
import resource
import struct
import sys
import warnings

MAX_SIDE = 1600
SEEN_PIXELS = 1024 * 1024  # as in pictures.py
STEP = 32  # her picture reader works in squares of this many pixels
MAX_PIXELS = 80_000_000
FORMATS = ["JPEG", "PNG", "WEBP", "GIF", "BMP", "TIFF", "HEIF", "AVIF"]  # Pillow opens MPO as a JPEG
NO_PICTURE, TOO_BIG, NOT_LOCKED = 2, 3, 4


def lock_down() -> None:
    os.unshare(os.CLONE_NEWUSER | os.CLONE_NEWNET)
    for what, limit in ((resource.RLIMIT_AS, 2 * 1024 ** 3), (resource.RLIMIT_CPU, 8),
                        (resource.RLIMIT_FSIZE, 0), (resource.RLIMIT_CORE, 0)):
        resource.setrlimit(what, (limit, limit))


def shut_out_files() -> None:
    """From here on this process opens, lists, makes and deletes no file at
    all (Landlock); what it has open, its pipes, still works."""
    libc = ctypes.CDLL(None, use_errno=True)
    version = libc.syscall(444, None, ctypes.c_size_t(0), 1)
    if version < 3:  # an older one lets a file be emptied
        raise OSError("Landlock is missing or too old")
    everything = ctypes.c_uint64((1 << (15 if version < 5 else 16)) - 1)  # every right to files this version knows
    rules = libc.syscall(444, ctypes.byref(everything), ctypes.c_size_t(8), 0)  # landlock_create_ruleset
    no_new_privs = 38
    if rules < 0 or libc.prctl(no_new_privs, 1, 0, 0, 0) or libc.syscall(446, rules, 0):  # landlock_restrict_self
        raise OSError(ctypes.get_errno(), "the files can't be shut out")
    os.close(rules)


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
