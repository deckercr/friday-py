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
from document_common import EMPTY, NO_DOCUMENT, NOT_LOCKED, TOO_BIG, Refused, found, in_parts, seen  # noqa: E402
from locked import lock_down, shut_out_files  # noqa: E402

MEMORY, CPU_SECONDS = 2 * 1024 ** 3, 20
MAX_CHARACTERS, MAX_PARTS, MAX_HEADINGS = 2_000_000, 1000, 1000  # as in documents.py
BROKEN = 7  # as in documents.py, the others are in document_common.py

_MARKDOWN_HEADING = re.compile(r"^#{1,6}[ \t]+(\S.*?)[ \t#]*$", re.MULTILINE)


def read_text(text: str) -> dict:
    parts = in_parts(seen(text))
    return found("text", parts, [[title, label] for label, piece, _ in parts
                                 for title in _MARKDOWN_HEADING.findall(piece)])


def load_readers() -> None:
    """Everything that reads documents, while files can still be opened. Python
    fetches each text encoding from its own file, the first time it is used.
    numpy, which openpyxl would load, starts threads, and a lock holds only the
    threads that come after it: so it is kept out."""
    global document_html, document_office, document_pdf, document_rtf
    sys.modules["numpy"] = None
    import document_html
    import document_office
    import document_pdf
    import document_rtf

    for name in {*encodings.aliases.aliases.values(), "utf_8_sig"}:
        try:
            codecs.lookup(name)
        except LookupError:
            pass  # only there on Windows
    document_office.warm_up()
    document_pdf.warm_up()


def read(data: bytes) -> dict:
    kind = filekinds.kind_of(data)
    if kind == filekinds.TEXT:
        return read_text(filekinds.decoded(data))
    if kind == filekinds.HTML:
        return document_html.read_html(filekinds.decoded(data))
    if kind == filekinds.RTF:
        return document_rtf.read_rtf(data)
    if kind == filekinds.PDF:
        return document_pdf.read_pdf(data)
    if kind == filekinds.ZIP:
        return document_office.read_office(data)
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
        return BROKEN
    pages = [png for *_, png in document["parts"] if png]
    document["parts"] = [[label, text, len(png or b"")] for label, text, png in document["parts"]]
    answer = json.dumps(document).encode()
    sys.stdout.buffer.write(struct.pack("<I", len(answer)) + answer + b"".join(pages))
    sys.stdout.buffer.flush()
    return 0


if __name__ == "__main__":
    sys.exit(main())
