"""A document as words: what she is given to read, and what the window shows when
somebody opens it. The two are the same text."""
from app.documents import CleanDocument, Part

DRAWN = "[This page is a picture.]"


def part_text(part: Part) -> str:
    text = part.text if part.text.endswith("\n") or not part.text else part.text + "\n"
    return f"[{part.label}]\n{DRAWN + chr(10) if part.png else ''}{text}"


def whole_text(clean: CleanDocument) -> str:
    return "".join(map(part_text, clean.parts))
