"""Reads PDF files: the words of each page that can be seen on it, and a drawing
of the pages that have none. Loaded by document_worker.py only."""
import ctypes
import io
import math
import re

import pypdfium2
import pypdfium2.raw as pdfium

from document_common import LOCKED, SMALLEST_PT, Refused, found, one_line, seen
from picture_worker import fitting, padded

MAX_PAGES, MAX_CHARACTERS = 1000, 2_000_000  # as in document_worker.py
MAX_DRAWN = 40  # as in documents.py
FEW_LETTERS = 20  # a page with fewer and a picture is a scan
LOOK_SCALE, LOOK_PIXELS = 1.5, 4_000_000
SEEN_CONTRAST = 40  # of 255, between the lightest and the darkest spot under the words
MAX_OBJECTS = 3000  # looked through on a page, for its pictures
NOT_KEPT = "[This page is a picture and couldn't be kept.]"

_WORD = re.compile(r"[^\W_]")
_HYPHEN = re.compile("[\x02\ufffe\uffff](?:\r?\n)?")  # how pdfium gives one at the end of a line
_COMMENT, _IMAGE, _PATH = pdfium.FPDF_ANNOT_TEXT, pdfium.FPDF_PAGEOBJ_IMAGE, pdfium.FPDF_PAGEOBJ_PATH


def _letters(words, start: int, end: int) -> str:
    """Code units to text; pdfium gives a rare letter in two halves."""
    units = (pdfium.FPDFText_GetUnicode(words.raw, n) for n in range(start, end))
    return "".join(map(chr, units)).encode("utf-16", "surrogatepass").decode("utf-16", "replace")


class Sight:
    """A page as it looks, to tell which of its words can be seen."""

    def __init__(self, page):
        self._page = page
        wide, high = page.get_size()
        scale = min(LOOK_SCALE, math.sqrt(LOOK_PIXELS / max(1.0, wide * high)))
        self._image = page.render(scale=scale, grayscale=True).to_pil()

    def _spot(self, x: float, y: float) -> tuple[int, int]:
        across, down = ctypes.c_int(), ctypes.c_int()
        pdfium.FPDF_PageToDevice(self._page.raw, 0, 0, *self._image.size, 0, x, y, across, down)
        return across.value, down.value

    def shows(self, left: float, bottom: float, right: float, top: float) -> bool:
        spots = [self._spot(left, bottom), self._spot(right, top)]
        (x0, x1), (y0, y1) = (sorted(axis) for axis in zip(*spots))
        x0, y0, x1, y1 = max(0, x0), max(0, y0), min(self._image.width, x1 + 1), min(self._image.height, y1 + 1)
        if x0 >= x1 or y0 >= y1:
            return False  # beside the page
        darkest, lightest = self._image.crop((x0, y0, x1, y1)).getextrema()
        return lightest - darkest >= SEEN_CONTRAST


def _inside(box: tuple, area: tuple) -> bool:
    x, y = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    return area[0] - 0.1 <= x <= area[2] + 0.1 and area[1] - 0.1 <= y <= area[3] + 0.1


def _tiny(words, area: tuple) -> bool:
    """Judged by a letter's whole box: a line of dots is low, and no small print."""
    if area[3] - area[1] >= SMALLEST_PT and area[2] - area[0] >= SMALLEST_PT:
        return False
    at = words.get_index((area[0] + area[2]) / 2, (area[1] + area[3]) / 2, 5, 5)
    if at is None:
        return False
    left, bottom, right, top = words.get_charbox(at, loose=True)
    return max(right - left, top - bottom) < SMALLEST_PT


def _not_drawn(words, area: tuple) -> bool:
    """Letters of a font that is neither in the file nor here: they leave the
    drawing empty though a reader's computer would show them."""
    text = words.get_text_bounded(*area)
    return any(ord(c) > 0x24F and c.isalpha() for c in text)


def _invisible(words, area: tuple) -> bool:
    at = words.get_index((area[0] + area[2]) / 2, (area[1] + area[3]) / 2, 5, 5)
    shape = pdfium.FPDFText_GetTextObject(words.raw, at) if at is not None else None
    return bool(shape) and pdfium.FPDFTextObj_GetTextRenderMode(shape) == pdfium.FPDF_TEXTRENDERMODE_INVISIBLE


def _words(page) -> tuple[str, bool]:
    """(what can be read on the page, whether some of its words can't be seen)"""
    words = page.get_textpage()
    try:
        count = words.count_chars()
        if count <= 0:
            return "", False
        sight, unseen = Sight(page), []
        for n in range(words.count_rects()):
            area = words.get_rect(n)
            if _WORD.search(words.get_text_bounded(*area) or "") is None:
                continue  # dots, lines and blanks tell nobody anything
            tiny = _tiny(words, area)
            if not tiny and min(area[2] - area[0], area[3] - area[1]) < 1:
                continue  # a row of dots or a line, close to a word
            if tiny or not sight.shows(*area) and (_invisible(words, area) or not _not_drawn(words, area)):
                unseen.append(area)
        if not unseen:
            return _letters(words, 0, count), False
        kept = [n for n in range(count) if not any(_inside(words.get_charbox(n), area) for area in unseen)]
        units = "".join(chr(pdfium.FPDFText_GetUnicode(words.raw, n)) for n in kept)
        text = units.encode("utf-16", "surrogatepass").decode("utf-16", "replace")
        # Blanks that go with it are nothing hidden.
        return text, sum(not c.isspace() for c in text) < sum(not c.isspace() for c in _letters(words, 0, count))
    finally:
        words.close()


def _drawn(page) -> bytes:
    """The page as the pictures she is given: see picture_worker.py."""
    from PIL import Image

    wide, high = page.get_size()
    big = 1600 / max(wide, high)
    size = fitting(max(1, round(wide * big)), max(1, round(high * big)))
    image = page.render(scale=size[0] / wide).to_pil().convert("RGB")
    clean = Image.new("RGB", (padded(size[0]), padded(size[1])), "white")
    clean.paste(image.crop((0, 0, *size)), (0, 0))
    out = io.BytesIO()
    clean.save(out, "PNG", compress_level=3)
    return out.getvalue()


def _things(page) -> tuple[int, int]:
    """(its pictures, its lines and shapes)"""
    pictures = shapes = 0
    for number, thing in enumerate(page.get_objects(max_depth=3)):
        pictures += thing.type == _IMAGE
        shapes += thing.type == _PATH
        if number >= MAX_OBJECTS:
            break
    return pictures, shapes


def _opened(document, number: int):
    """(the page, whether it holds comments). What was filled in on a form, or
    typed onto the page, is made part of it."""
    page = document[number]
    count, comments = pdfium.FPDFPage_GetAnnotCount(page.raw), False
    for n in range(min(count, 1000)):
        note = pdfium.FPDFPage_GetAnnot(page.raw, n)
        comments = comments or pdfium.FPDFAnnot_GetSubtype(note) == _COMMENT
        pdfium.FPDFPage_CloseAnnot(note)
    if count > 0 and pdfium.FPDFPage_Flatten(page.raw, pdfium.FLAT_NORMALDISPLAY) == pdfium.FLATTEN_SUCCESS:
        page.close()
        page = document[number]
    return page, comments


def _headings(document) -> list[list[str]]:
    out = []
    for entry in document.get_toc(max_depth=5):
        place = entry.get_dest()
        number, title = place.get_index() if place is not None else None, one_line(seen(entry.get_title()))
        if number is not None and title:
            out.append([title, f"page {number + 1}"])
        if len(out) >= 1000:
            break
    return out


def read_pdf(data: bytes) -> dict:
    try:
        document = pypdfium2.PdfDocument(data)
    except pypdfium2.PdfiumError as problem:
        if problem.err_code == pdfium.FPDF_ERR_PASSWORD:
            raise Refused(LOCKED) from None
        raise
    document.init_forms()
    parts, hidden, pictures, drawn, size = [], False, 0, 0, 0
    for number in range(min(len(document), MAX_PAGES)):
        page, comments = _opened(document, number)
        text, some_hidden = _words(page)
        text = seen(_HYPHEN.sub("-", text))
        hidden = hidden or some_hidden or comments
        its_pictures, shapes = _things(page)
        png = None
        if len("".join(text.split())) < FEW_LETTERS and (its_pictures or shapes > 50):
            if drawn < MAX_DRAWN:
                png, drawn = _drawn(page), drawn + 1
            else:
                text = NOT_KEPT
        else:
            pictures += its_pictures
        page.close()
        parts.append([f"page {number + 1}", text, png])
        size += len(text)
        if size > MAX_CHARACTERS:
            break
    result = found("pdf", parts, _headings(document), hidden, pictures)
    result["cut"] = len(parts) < len(document)
    return result


def warm_up() -> None:
    """Has pdfium and Pillow fetch what they load only when first used."""
    from PIL import Image, PngImagePlugin  # noqa: F401

    document = pypdfium2.PdfDocument.new()
    page = document.new_page(100, 100)
    _words(page)
    _drawn(page)
