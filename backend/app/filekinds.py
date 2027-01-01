"""What kind of file somebody gave her, told by what is in it and never by its
name. Loaded by the backend and by document_worker.py, so it imports nothing of
Friday's."""
import codecs
import re

PDF, ZIP, RTF, OLD, HTML, TEXT, UNKNOWN = "pdf", "zip", "rtf", "old", "html", "text", ""

_OLD_OFFICE = bytes.fromhex("D0CF11E0A1B11AE1")  # doc, xls, ppt; a newer one with a password is in here too
# This runs in the backend itself. Each piece ends in one place only and is never
# tried again (the "+" behind it), or a file could keep it busy for good.
_BEFORE_HTML = r"(?:\s|<\?xml[^>]{0,200}>|<!--(?:(?!-->).){0,2000}+-->)*+"
_HTML = re.compile(_BEFORE_HTML + r"<(?:!doctype\s+html|html)\b", re.IGNORECASE | re.DOTALL)
_BINARY = re.compile(r"[\x00-\x08\x0e-\x1a\x1c-\x1f]")
_BOMS = ((codecs.BOM_UTF8, "utf-8-sig"), (codecs.BOM_UTF32_LE, "utf-32"), (codecs.BOM_UTF32_BE, "utf-32"),
         (codecs.BOM_UTF16_LE, "utf-16"), (codecs.BOM_UTF16_BE, "utf-16"))
_PICTURES = (b"\xff\xd8\xff", b"\x89PNG\r\n\x1a\n", b"GIF87a", b"GIF89a", b"II*\0", b"MM\0*", b"II+\0", b"MM\0+")


def decoded(data: bytes) -> str | None:
    """The words of a text file, or None when it is no text."""
    for bom, encoding in _BOMS:
        if data.startswith(bom):
            try:
                text = data.decode(encoding)
            except UnicodeDecodeError:
                return None
            return None if "\0" in text else text
    if b"\0" in data:
        # UTF-16 without its mark: every other byte of western text is 0.
        sample = data[:4096]
        for zeros, encoding in ((sample[1::2], "utf-16-le"), (sample[::2], "utf-16-be")):
            if zeros.count(0) > len(zeros) * 0.7:
                try:
                    text = data.decode(encoding)
                except UnicodeDecodeError:
                    return None
                return None if _BINARY.search(text) else text
        return None
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError:
        pass
    try:
        text = data.decode("cp1252")
    except UnicodeDecodeError:
        return None
    return None if _BINARY.search(text) else text


def is_picture(data: bytes) -> bool:
    return data.startswith(_PICTURES) or (data[:4] == b"RIFF" and data[8:12] == b"WEBP") \
        or data[4:8] == b"ftyp" or (data[:2] == b"BM" and b"\0" in data[:30])


def kind_of(data: bytes) -> str:
    """"pdf", "zip", "rtf", "old", "html", "text", or "" for anything else."""
    if data.lstrip().startswith(b"%PDF-") or (b"%PDF-" in data[:1024] and b"startxref" in data[-2048:]):
        return PDF
    if data.startswith(b"PK\x03\x04"):
        return ZIP
    if data.startswith(_OLD_OFFICE):
        return OLD
    if data.lstrip().startswith(b"{\\rtf"):
        return RTF
    text = decoded(data)
    if text is None:
        return UNKNOWN
    return HTML if _HTML.match(text[:8192]) else TEXT
