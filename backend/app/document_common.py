"""What the document readers share. Loaded by document_worker.py only, inside
its locked-down process; imports nothing of Friday's."""
import io
import re
import zipfile

NO_DOCUMENT, TOO_BIG, NOT_LOCKED, LOCKED, EMPTY = 2, 3, 4, 5, 6  # exit codes, as in documents.py
PART_CHARACTERS = 2500
SHEET_ROWS = 200  # in one part
MAX_UNPACKED, MAX_MEMBERS = 200_000_000, 5000
WHITE = (255, 255, 255)
SMALLEST_PT = 3.0  # smaller is not meant to be read
HEADING = "\x01"  # before a line that is a heading; seen() takes it out of the file's own words

# What nobody sees in a text: control characters, and those without a width or
# that turn the direction of the words.
_UNSEEN = re.compile("[\x00-\x08\x0e-\x1f\x7f-\x9f\xad\u034f\u061c\u115f\u1160\u17b4\u17b5\u180b-\u180f\u200b-\u200f"
                     "\u202a-\u202e\u2060-\u206f\u3164\ufe00-\ufe0f\ufeff\uffa0\ufff0-\ufffb\ud800-\udfff"
                     "\U000e0000-\U000e0fff]")
_NEW_LINE = re.compile("\r\n|[\r\x0b\x0c\x85\u2028\u2029]")
_MARK = re.compile(HEADING + r"#*[ ]?(.*)")


class Refused(Exception):
    """It can't be read, and why: an exit code."""

    def __init__(self, code: int):
        super().__init__(code)
        self.code = code


def seen(text: str) -> str:
    """The text without what nobody sees in it."""
    return _UNSEEN.sub("", _NEW_LINE.sub("\n", text))


def unseen_ink(ink: tuple | None, back: tuple | None) -> bool:
    """Words of this colour can't be told from what is behind them. None: not
    known, and then they count as seen."""
    return ink is not None and back is not None and max(abs(a - b) for a, b in zip(ink, back)) < 32


def hex_color(value: str | None) -> tuple | None:
    value = (value or "").lstrip("#")
    return tuple(int(value[i:i + 2], 16) for i in (0, 2, 4)) if re.fullmatch(r"[0-9a-fA-F]{6}", value) else None


def one_line(text: str) -> str:
    return " ".join(text.replace(HEADING, "").split())


def as_row(cells: list[str]) -> str:
    """A table row; the only filled cell of a row is a text of its own."""
    filled = [cell for cell in cells if cell.strip()]
    if len(filled) <= 1:
        return filled[0].strip("\n") + "\n" if filled else ""
    return joined(cells) + "\n"


def joined(cells: list[str]) -> str:
    """Side by side, without the empty ones at the end."""
    last = max((n for n, cell in enumerate(cells, 1) if cell.strip()), default=0)
    return " | ".join(map(one_line, cells[:last]))


def heading(text: str, level: int = 1) -> str:
    return f"{HEADING}{'#' * max(1, min(level, 6))} {one_line(text)}\n"


def in_parts(text: str) -> list[list]:
    """Cut at line ends into parts of about PART_CHARACTERS."""
    pieces, piece, size = [], [], 0
    for line in text.splitlines(keepends=True):
        for at in range(0, len(line), PART_CHARACTERS):
            if size and size + len(line) - at > PART_CHARACTERS:
                pieces.append("".join(piece))
                piece, size = [], 0
            taken = line[at:at + PART_CHARACTERS]
            piece.append(taken)
            size += len(taken)
    if piece:
        pieces.append("".join(piece))
    return [[f"part {number}", piece, None] for number, piece in enumerate(pieces, 1)]


def found(kind: str, parts: list, headings: list = (), hidden: bool = False, pictures: int = 0) -> dict:
    return {"kind": kind, "parts": parts, "headings": list(headings), "hidden": hidden, "pictures": pictures, "cut": False}


def with_headings(kind: str, parts: list, hidden: bool, pictures: int) -> dict:
    """The document whose headings are the lines that start with HEADING."""
    headings = [[title, label] for label, text, _ in parts for title in _MARK.findall(text) if title.strip()]
    return found(kind, [[label, text.replace(HEADING, ""), png] for label, text, png in parts], headings, hidden, pictures)


def sheet_parts(name: str, rows) -> list[list]:
    """A sheet's rows, each (its number, its words), some hundreds to a part."""
    parts, lines, first, last, size = [], [], 0, 0, 0
    name = name[:100]  # a label is cut at 200, and its rows have to stay on it

    def close() -> None:
        if lines:
            parts.append([f"sheet {name}, rows {first}-{last}", "".join(lines), None])

    for number, line in rows:
        if lines and (number >= first + SHEET_ROWS or size + len(line) > 2 * PART_CHARACTERS):
            close()
            lines, size = [], 0
        if not lines:
            first = number
        last = number
        lines.append(line)
        size += len(line)
    close()
    return parts


class Pack:
    """A zip's files, once it is sure that they don't unpack to too much. What
    the zip says about their sizes is not believed: they are counted."""

    def __init__(self, data: bytes):
        self._zip = zipfile.ZipFile(io.BytesIO(data))
        members = self._zip.infolist()
        if len(members) > MAX_MEMBERS:
            raise Refused(TOO_BIG)
        if any(member.flag_bits & 1 for member in members):
            raise Refused(LOCKED)
        left = MAX_UNPACKED
        for member in members:
            with self._zip.open(member) as unpacked:
                while piece := unpacked.read(1 << 20):
                    left -= len(piece)
                    if left < 0:
                        raise Refused(TOO_BIG)
        self.names = [member.filename for member in members]

    def __contains__(self, name: str) -> bool:
        return name in self.names

    def read(self, name: str) -> bytes:
        return self._zip.read(name)
