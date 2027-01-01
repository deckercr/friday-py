"""Reads one document: the file on stdin, on stdout the length of a JSON text
(little-endian uint32), that text, and the pages that had to be drawn as PNGs one
after the other. Run by documents.py as its own process; whatever a broken or
hostile file does to the libraries that read it stays in here, without a network,
without any file and without anything secret. Of Friday's it loads only the locks
and the other readers, all before the files are shut out."""
import codecs
import encodings.aliases
import json
import os
import re
import struct
import sys

sys.path.append(os.path.dirname(os.path.abspath(__file__)))  # started with -I
import filekinds  # noqa: E402
from locked import lock_down, shut_out_files  # noqa: E402

MEMORY, CPU_SECONDS = 2 * 1024 ** 3, 20
MAX_CHARACTERS, MAX_PARTS, MAX_HEADINGS = 2_000_000, 1000, 1000  # as in documents.py
PART_CHARACTERS = 2500
NO_DOCUMENT, TOO_BIG, NOT_LOCKED, LOCKED, EMPTY = 2, 3, 4, 5, 6

# What nobody sees in a text: control characters, and those without a width or
# that turn the direction of the words.
_UNSEEN = re.compile("[\x00-\x08\x0e-\x1f\x7f-\x9f\xad\u034f\u061c\u115f\u1160\u17b4\u17b5\u180b-\u180f\u200b-\u200f"
                     "\u202a-\u202e\u2060-\u206f\u3164\ufe00-\ufe0f\ufeff\uffa0\ufff0-\ufffb\ud800-\udfff"
                     "\U000e0000-\U000e0fff]")
_NEW_LINE = re.compile("\r\n|[\r\x0b\x0c\x85\u2028\u2029]")
_MARKDOWN_HEADING = re.compile(r"^#{1,6}[ \t]+(\S.*?)[ \t#]*$", re.MULTILINE)


class Refused(Exception):
    """It can't be read, and why: an exit code."""

    def __init__(self, code: int):
        super().__init__(code)
        self.code = code


def seen(text: str) -> str:
    """The text without what nobody sees in it."""
    return _UNSEEN.sub("", _NEW_LINE.sub("\n", text))


def in_parts(text: str) -> list[list]:
    """Cut at line ends into parts of about PART_CHARACTERS."""
    pieces, piece, size = [], [], 0
    for line in text.splitlines(keepends=True):
        while line:
            if size and size + len(line) > PART_CHARACTERS:
                pieces.append("".join(piece))
                piece, size = [], 0
            taken, line = line[:PART_CHARACTERS], line[PART_CHARACTERS:]
            piece.append(taken)
            size += len(taken)
    if piece:
        pieces.append("".join(piece))
    return [[f"part {number}", piece, None] for number, piece in enumerate(pieces, 1)]


def found(kind: str, parts: list, headings: list = (), hidden: bool = False, pictures: int = 0) -> dict:
    return {"kind": kind, "parts": parts, "headings": list(headings), "hidden": hidden, "pictures": pictures, "cut": False}


def read_text(text: str) -> dict:
    parts = in_parts(seen(text))
    return found("text", parts, [[title, label] for label, piece, _ in parts
                                 for title in _MARKDOWN_HEADING.findall(piece)])


def load_readers() -> None:
    """Everything that reads documents, while files can still be opened. Python
    fetches each text encoding from its own file, the first time it is used."""
    for name in {*encodings.aliases.aliases.values(), "utf_8_sig"}:
        try:
            codecs.lookup(name)
        except LookupError:
            pass  # only there on Windows


def read(data: bytes) -> dict:
    kind = filekinds.kind_of(data)
    if kind == filekinds.TEXT:
        return read_text(filekinds.decoded(data))
    raise Refused(NO_DOCUMENT)


def limited(document: dict) -> dict:
    """No more of it than is kept; `cut` says when there was more."""
    left, parts = MAX_CHARACTERS, []
    for label, text, png in document["parts"]:
        if len(parts) == MAX_PARTS or left <= 0:
            document["cut"] = True
            break
        if len(text) > left:
            document["cut"], text = True, text[:left]
        left -= len(text)
        parts.append([label, text, png])
    kept = {label for label, *_ in parts}
    document["parts"] = parts
    document["headings"] = [[title[:200], label] for title, label in document["headings"] if label in kept][:MAX_HEADINGS]
    return document


def main() -> int:
    try:
        lock_down(MEMORY, CPU_SECONDS)
        load_readers()
        shut_out_files()
    except Exception:
        return NOT_LOCKED
    data = sys.stdin.buffer.read()
    try:
        document = limited(read(data))
        if not any(text.strip() or png for _, text, png in document["parts"]):
            return EMPTY
    except Refused as refused:
        return refused.code
    except MemoryError:
        return TOO_BIG
    except Exception:
        return NO_DOCUMENT
    pages = [png for *_, png in document["parts"] if png]
    document["parts"] = [[label, text, len(png or b"")] for label, text, png in document["parts"]]
    answer = json.dumps(document).encode()
    sys.stdout.buffer.write(struct.pack("<I", len(answer)) + answer + b"".join(pages))
    sys.stdout.buffer.flush()
    return 0


if __name__ == "__main__":
    sys.exit(main())
