"""Reads RTF files, with what they hide left out. Loaded by document_worker.py only."""
import re

from document_common import SMALLEST_PT, WHITE, in_parts, one_line, seen, unseen_ink, with_headings

_TOKEN = re.compile(r"\\([a-zA-Z]{1,32})(-?\d{1,10})? ?|\\'([0-9a-fA-F]{2})|\\(.)|([{}])|([\r\n]+)|([^\\{}\r\n]+)", re.DOTALL)
_CODE_PAGES = {0: "cp1252", 77: "mac_roman", 128: "cp932", 129: "cp949", 134: "gbk", 136: "big5", 161: "cp1253", 162: "cp1254",
               163: "cp1258", 177: "cp1255", 178: "cp1256", 186: "cp1257", 204: "cp1251", 222: "cp874", 238: "cp1250"}
_SIGNS = {"tab": "\t", "line": "\n", "emdash": "\u2014", "endash": "\u2013", "bullet": "\u2022", "lquote": "\u2018",
          "rquote": "\u2019", "ldblquote": "\u201c", "rdblquote": "\u201d", "emspace": " ", "enspace": " ", "qmspace": " "}
_NO_WORDS = {"stylesheet", "info", "fldinst", "objdata", "nonshppict", "sn", "sv", "themedata", "colorschememapping", "datastore",
             "filetbl", "listtable", "listoverridetable", "revtbl", "rsidtbl", "generator", "pgdsctbl", "xmlnstbl", "bkmkstart",
             "bkmkend", "template", "datafield", "formfield", "atnid", "atnauthor", "atnref", "atndate", "xe", "tc"}
_CELL = "\x02"


def read_rtf(data: bytes) -> dict:
    source = data.decode("latin-1")
    page, fonts, colors = "cp1252", {}, []
    plain = {"ink": 0, "size": 12.0, "gone": False, "back": False, "cut": False}
    state = {**plain, "skip": "", "font": None, "uc": 1, "table": False, "ground": False, "after": "", "star": False}
    stack: list[dict] = []
    out: list[str] = []
    waiting = bytearray()  # letters of a code page, where one may take two bytes
    hidden, pictures, drop, rows_painted = False, 0, 0, False
    red = [None, None, None]

    def put(text: str) -> None:
        nonlocal hidden
        if state["skip"] or not text:
            return
        ink = colors[state["ink"]] if 0 <= state["ink"] < len(colors) else None
        back = None if state["back"] or state["ground"] or rows_painted and state["table"] else WHITE
        if text.strip() and (state["gone"] or state["cut"] or state["size"] < SMALLEST_PT or unseen_ink(ink, back)):
            hidden = True
            return
        out.append(text)

    def flush() -> None:
        if waiting:
            code = fonts.get(state["font"], page)
            text = bytes(waiting).decode(code, "replace")
            waiting.clear()
            put(seen(text))

    at, end = 0, len(source)
    while at < end:
        token = _TOKEN.match(source, at)
        if token is None:
            break
        at = token.end()
        word, number, letter, sign, brace, _, text = token.groups()
        if text is not None or letter is not None:
            raw = bytes([int(letter, 16)]) if letter is not None else text.encode("latin-1")
            if drop:
                taken = min(drop, len(raw))
                drop -= taken
                raw = raw[taken:]
            if state["skip"] == "colors":
                for c in raw.decode("latin-1"):
                    if c == ";":
                        colors.append(tuple(v or 0 for v in red) if any(v is not None for v in red) else None)
                        red = [None, None, None]
            elif not state["skip"]:
                waiting += raw
            continue
        if word != "u":
            flush()
        if brace == "{":
            drop = 0
            stack.append(dict(state))
            state = {**state, "after": "", "star": False}
        elif brace == "}":
            drop = 0
            put(state["after"])
            state = stack.pop() if stack else state
        elif sign is not None:
            if sign == "*":
                state["star"] = True
            elif drop:
                drop -= 1
            elif sign in "\r\n":
                put("\n")
            else:
                put({"~": " ", "_": "-", "-": ""}.get(sign, sign if sign in "\\{}" else ""))
        elif word is not None:
            value = int(number) if number else None
            if word == "bin":
                at += max(0, value or 0)
                continue
            starred, state["star"] = state["star"], False
            if word == "fonttbl":
                state["skip"] = "fonts"
            elif word == "colortbl":
                state["skip"] = "colors"
            elif word in ("red", "green", "blue") and state["skip"] == "colors":
                red[("red", "green", "blue").index(word)] = min(value or 0, 255)
            elif word == "f":
                state["font"] = value
            elif word == "fcharset" and state["skip"] == "fonts":
                if value in _CODE_PAGES and value:
                    fonts[state["font"]] = _CODE_PAGES[value]
            elif word == "pict":
                pictures += not state["skip"]
                state["skip"] = "picture"
            elif word == "annotation":
                hidden, state["skip"] = True, "comment"
            elif word in _NO_WORDS or starred and word != "shpinst":
                state["skip"] = state["skip"] or "other"
            elif word == "ansicpg":
                try:
                    b"".decode(f"cp{value}")
                    page = f"cp{value}"
                except LookupError:
                    pass
            elif word == "uc":
                state["uc"] = max(0, min(value or 0, 10))
            elif word == "u" and value is not None:
                flush()
                if not state["skip"]:
                    put(chr(value % 65536))
                drop = state["uc"]
            elif word == "plain":
                state.update(plain)
            elif word == "pard":
                state.update(table=False, ground=False)
            elif word == "intbl":
                state["table"] = True
            elif word == "trowd":
                rows_painted = False
            elif word in ("clcbpat", "clshdng"):
                rows_painted = True
            elif word in ("cbpat", "shading"):
                state["ground"] = True
            elif word in ("cb", "highlight", "chcbpat"):
                state["back"] = bool(value)
            elif word == "cf":
                state["ink"] = value or 0
            elif word == "fs":
                state["size"] = (value if value is not None else 24) / 2
            elif word == "v":
                state["gone"] = value != 0
            elif word == "deleted":
                state["cut"] = value != 0
            elif word == "footnote":
                put(" [note: ")
                state["after"] = "]"
            elif word in ("cell", "nestcell"):
                out.append(_CELL)
            elif word in ("row", "nestrow"):
                out.append("\n")
            elif word in ("par", "sect", "page"):
                if not state["skip"]:
                    out.append(" " if state["table"] else "\n")
            elif word in _SIGNS:
                put(_SIGNS[word])
    flush()
    text = "".join(out).encode("utf-16", "surrogatepass").decode("utf-16", "replace")
    lines = []
    for line in text.split("\n"):
        if _CELL in line:
            line = " | ".join(one_line(cell) for cell in line.split(_CELL)).rstrip(" |")
        if line.strip():
            lines.append(line.rstrip(" ") + "\n")
    return with_headings("rtf", in_parts("".join(lines)), hidden, pictures)
