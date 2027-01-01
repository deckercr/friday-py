"""A document somebody gives her is read by a separate, locked-down process
(document_worker.py). What comes back is words in numbered parts, and a picture
of each page that has no words; only that is kept, shown and sent to the model."""
import json
import logging
import struct
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

from app.filekinds import OLD, UNKNOWN, kind_of
from app.pictures import run_worker

logger = logging.getLogger(__name__)

WORKER_FILE = Path(__file__).with_name("document_worker.py")
WORKER = [sys.executable, "-I", str(WORKER_FILE)]
MAX_CHARACTERS = 2_000_000  # of one document; the worker stops there too
MAX_PARTS = 1000
MAX_HEADINGS = 1000
MAX_DRAWN = 40
MAX_ANSWER = 300_000_000  # bytes: that much text and as many pages, and no more is taken from the reader
_LABELS = {"pdf": ("PDF", "page"), "docx": ("Word", ""), "odt": ("OpenDocument", ""), "rtf": ("RTF", ""), "text": ("Text", ""),
           "xlsx": ("Excel", "sheet"), "ods": ("Spreadsheet", "sheet"), "pptx": ("PowerPoint", "slide"),
           "odp": ("Presentation", "slide"), "epub": ("Book", ""), "html": ("Web page", "")}
KINDS = tuple(_LABELS)

NO_DOCUMENT_TEXT = "I can't read that kind of file."
BROKEN_TEXT = "I can't read that file, it seems to be damaged."
TOO_BIG_TEXT = "That file is too big for me to read."
TOO_SLOW_TEXT = "That file took too long to read."
NOT_SAFE_TEXT = "I can't open documents safely right now."
LOCKED_TEXT = "That file is locked with a password."
EMPTY_TEXT = "That file is empty."
OLD_TEXT = ("I can't read that older kind of Office file, or it is locked. Please save a newer copy without a password.")

# The worker's exit codes.
_OTHER_KIND, _TOO_BIG, _NOT_LOCKED, _LOCKED, _EMPTY = 2, 3, 4, 5, 6
_REFUSALS = {_OTHER_KIND: NO_DOCUMENT_TEXT, _TOO_BIG: TOO_BIG_TEXT, _NOT_LOCKED: NOT_SAFE_TEXT, _LOCKED: LOCKED_TEXT, _EMPTY: EMPTY_TEXT}
_PNG = b"\x89PNG\r\n\x1a\n"


class NotADocument(ValueError):
    """It can't be read; the text is shown to the user."""


@dataclass(frozen=True)
class Part:
    label: str  # "page 3", "slide 2", "sheet Costs, rows 1-200", "part 4"
    text: str
    png: bytes | None = None  # the page drawn, when it has no words


@dataclass(frozen=True)
class CleanDocument:
    kind: str
    parts: tuple[Part, ...]
    headings: tuple[tuple[str, str], ...]  # (title, the label of its part)
    hidden: bool  # it held text a reader doesn't see; that is left out
    pictures: int  # left out too
    cut: bool  # there was more than is kept

    @property
    def label(self) -> str:
        """What it is, for the user: "PDF, 12 pages"."""
        name, piece = _LABELS[self.kind]
        count = len(self.headings) if piece == "sheet" else len(self.parts)
        return f"{name}, {count} {piece}{'' if count == 1 else 's'}" if piece else name


def _parsed(answer: bytes) -> CleanDocument:
    """The worker's answer; ValueError when it has any other shape, as it may
    after a file took the worker over."""
    length, = struct.unpack_from("<I", answer)
    body, pages = answer[4:4 + length], answer[4 + length:]
    if len(body) != length:
        raise ValueError("cut short")
    found = json.loads(body)
    parts, at = [], 0
    for label, text, size in found["parts"]:
        png = None
        if size:
            png, at = pages[at:at + size], at + size
            if len(png) != size or not png.startswith(_PNG):
                raise ValueError("no picture")
        if not isinstance(label, str) or not isinstance(text, str):
            raise ValueError("no text")
        parts.append(Part(label[:200], text, png))
    if not parts or at != len(pages) or found["kind"] not in KINDS or len(parts) > MAX_PARTS \
            or sum(len(p.text) for p in parts) > MAX_CHARACTERS or sum(p.png is not None for p in parts) > MAX_DRAWN:
        raise ValueError("not as agreed")
    headings = tuple((str(title)[:200], str(label)[:200]) for title, label in found["headings"][:MAX_HEADINGS])
    pictures = found["pictures"]
    if type(pictures) is not int or pictures < 0:
        raise ValueError("no count")
    return CleanDocument(found["kind"], tuple(parts), headings, bool(found["hidden"]), pictures, bool(found["cut"]))


def clean_document(data: bytes, timeout_s: float = 30.0) -> CleanDocument:
    """Its words, as a reader would see them. NotADocument if it can't be read."""
    kind = kind_of(data)
    if kind == OLD:
        raise NotADocument(OLD_TEXT)
    if kind == UNKNOWN:
        raise NotADocument(NO_DOCUMENT_TEXT)
    try:
        done = run_worker(WORKER, data, timeout_s, MAX_ANSWER)
    except subprocess.TimeoutExpired:
        logger.warning("a document took more than %.1f s to read", timeout_s)
        raise NotADocument(TOO_SLOW_TEXT) from None
    if done.returncode == _NOT_LOCKED:
        logger.error("documents can't be read: the reader can't be shut off")
    if done.returncode in _REFUSALS:
        raise NotADocument(_REFUSALS[done.returncode])
    if done.returncode < 0:  # killed: more work or memory than it may use
        raise NotADocument(TOO_BIG_TEXT)
    try:
        if done.returncode != 0:
            raise ValueError("it gave up")
        return _parsed(done.stdout)
    except (ValueError, KeyError, TypeError, RecursionError, struct.error):
        raise NotADocument(BROKEN_TEXT) from None
