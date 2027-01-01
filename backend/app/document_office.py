"""Reads Word, Excel and PowerPoint files, and hands other zips to their own
reader. Loaded by document_worker.py only."""
import io
import posixpath
import re
import zipfile
from datetime import date, datetime, time

import openpyxl
import openpyxl.reader.excel
from defusedxml.ElementTree import fromstring

import document_html
import document_odf
from document_common import (
    NO_DOCUMENT, SMALLEST_PT, WHITE, Pack, Refused, as_row, heading, hex_color, in_parts, one_line, seen,
    sheet_parts, unseen_ink, with_headings)

openpyxl.reader.excel.find_images = lambda *_: ([], [])  # pictures and charts are never opened


def name_of(element) -> str:
    return element.tag.rpartition("}")[2] if isinstance(element.tag, str) else ""


def attr(element, name: str, default: str | None = None) -> str | None:
    """An attribute by its own name, whatever its namespace."""
    for key, value in element.attrib.items():
        if key.rpartition("}")[2] == name:
            return value
    return default


def child(element, name: str):
    return next((c for c in element if name_of(c) == name), None) if element is not None else None


def every(element, *names: str):
    return (e for e in element.iter() if name_of(e) in names)


def on(element) -> bool:
    return (attr(element, "val", "1") or "1").lower() not in ("0", "false", "off")


def targets(pack: Pack, part: str) -> dict[str, tuple[str, str]]:
    """What a part of the file points to: by id, (its kind, its name)."""
    folder, name = posixpath.split(part)
    rels = posixpath.join(folder, "_rels", f"{name}.rels")
    if rels not in pack:
        return {}
    return {attr(r, "Id", ""): (attr(r, "Type", "").rpartition("/")[2],
                               posixpath.normpath(posixpath.join("/", folder, attr(r, "Target", ""))).lstrip("/"))
            for r in fromstring(pack.read(rels)) if attr(r, "TargetMode") != "External"}


def read_office(data: bytes) -> dict:
    pack = Pack(data)
    if "mimetype" in pack:
        kind = pack.read("mimetype")[:200].decode("ascii", "replace").strip()
        if kind == "application/epub+zip":
            return document_html.read_epub(pack)
        return document_odf.read_odf(pack, kind)
    if "[Content_Types].xml" not in pack:
        raise Refused(NO_DOCUMENT)
    types = {attr(t, "PartName", "").lstrip("/"): attr(t, "ContentType", "") for t in fromstring(pack.read("[Content_Types].xml"))}
    main = next((name for kind, name in targets(pack, "").values() if kind == "officeDocument"), "")
    kind = types.get(main, "")
    if "wordprocessingml" in kind or "ms-word." in kind:
        return Word(pack, main).read()
    if "spreadsheetml" in kind or "ms-excel.sheet.macro" in kind.lower() or "ms-excel.template.macro" in kind.lower():
        return read_workbook(pack, data)
    if "presentationml" in kind or "ms-powerpoint." in kind:
        return Slides(pack, main).read()
    raise Refused(NO_DOCUMENT)


# Word

def _roman(number: int) -> str:
    out = ""
    for value, sign in ((1000, "m"), (900, "cm"), (500, "d"), (400, "cd"), (100, "c"), (90, "xc"), (50, "l"), (40, "xl"),
                        (10, "x"), (9, "ix"), (5, "v"), (4, "iv"), (1, "i")):
        out += sign * (number // value)
        number %= value
    return out


def _letter(number: int) -> str:
    return chr(97 + (number - 1) % 26) * ((number - 1) // 26 + 1)


def _counted(number: int, how: str) -> str:
    number = max(0, min(number, 5000))
    if how in ("lowerLetter", "upperLetter") and number:
        return _letter(number) if how == "lowerLetter" else _letter(number).upper()
    if how in ("lowerRoman", "upperRoman"):
        return _roman(number) if how == "lowerRoman" else _roman(number).upper()
    return f"{number:02d}" if how == "decimalZero" else str(number)


class Numbers:
    """The numbers Word writes before paragraphs; the file holds only how to count."""

    def __init__(self, xml: bytes | None):
        self._lists, self._of, self._counts, self._begun = {}, {}, {}, set()
        root = fromstring(xml) if xml else ()
        for element in root:
            if name_of(element) == "abstractNum":
                levels = {}
                for level in element:
                    if name_of(level) == "lvl":
                        style = child(level, "pStyle")
                        levels[int(attr(level, "ilvl", "0"))] = (
                            int(attr(child(level, "start"), "val", "1")) if child(level, "start") is not None else 1,
                            attr(child(level, "numFmt"), "val", "decimal") if child(level, "numFmt") is not None else "decimal",
                            attr(child(level, "lvlText"), "val", "") if child(level, "lvlText") is not None else "",
                            attr(style, "val") if style is not None else None)
                self._lists[attr(element, "abstractNumId")] = levels
            elif name_of(element) == "num" and child(element, "abstractNumId") is not None:
                again = {int(attr(o, "ilvl", "0")): int(attr(s, "val", "1")) for o in element
                         if name_of(o) == "lvlOverride" and (s := child(o, "startOverride")) is not None}
                self._of[attr(element, "numId")] = (attr(child(element, "abstractNumId"), "val"), again)

    def before(self, number: str | None, level: int | None, style: str | None) -> str:
        which, again = self._of.get(number, (None, {}))
        levels = self._lists.get(which)
        if not levels:
            return ""
        if level is None:
            level = next((n for n, (*_, of) in levels.items() if of and of == style), 0)
        if level not in levels:
            return ""
        counts = self._counts.setdefault(which, {})
        if number not in self._begun:
            self._begun.add(number)
            for at, start in again.items():
                counts[at] = start - 1
        counts[level] = counts.get(level, levels[level][0] - 1) + 1
        for deeper in [n for n in counts if n > level]:
            del counts[deeper]
        _, how, shape, _ = levels[level]
        if how == "bullet":
            return "- "
        if how == "none":
            return ""

        def count(match) -> str:
            at = int(match[1]) - 1
            start, style_of, *_ = levels.get(at, (1, "decimal"))
            return _counted(counts.get(at, start), style_of)
        text = seen(re.sub(r"%([1-9])", count, shape)).strip()
        return text + " " if text else ""


class Word:
    def __init__(self, pack: Pack, main: str):
        self._pack, self._main = pack, main
        self._at = targets(pack, main)
        self._hidden, self._pictures = False, 0
        self._styles, self._default = self._read_styles()
        folder = posixpath.dirname(main)
        number = posixpath.join(folder, "numbering.xml")
        self._numbers = Numbers(pack.read(number) if number in pack else None)
        self._folder = folder
        self._notes: list[tuple[str, str]] = []
        self._boxes: list[str] = []

    def _member(self, name: str):
        name = posixpath.join(self._folder, name)
        return fromstring(self._pack.read(name)) if name in self._pack else None

    def _read_styles(self) -> tuple[dict, dict]:
        name = posixpath.join(posixpath.dirname(self._main), "styles.xml")
        styles, default = {}, {}
        for element in fromstring(self._pack.read(name)) if name in self._pack else ():
            if name_of(element) == "docDefaults":
                default = self._looks(child(child(element, "rPrDefault"), "rPr"))
            if name_of(element) != "style":
                continue
            props = child(element, "pPr")
            outline = child(props, "outlineLvl")
            named = re.fullmatch(r"heading (\d)", (attr(child(element, "name"), "val", "") if child(element, "name") is not None
                                                  else "").lower())
            title = child(element, "name") is not None and attr(child(element, "name"), "val", "").lower() == "title"
            styles[attr(element, "styleId")] = {
                "based": attr(child(element, "basedOn"), "val") if child(element, "basedOn") is not None else None,
                "looks": {**self._looks(child(element, "rPr")), **self._fill(props)},
                "level": int(named[1]) if named else 1 if title
                else int(attr(outline, "val", "9")) + 1 if outline is not None and int(attr(outline, "val", "9")) < 9 else None,
                "number": child(props, "numPr"),
                "shaded": any(hex_color(attr(s, "fill")) not in (None, WHITE) for s in every(element, "shd"))}
        return styles, default

    @staticmethod
    def _fill(props) -> dict:
        shade = child(props, "shd")
        if shade is None:
            return {}
        pattern = attr(shade, "val", "clear")
        value = attr(shade, "color") if pattern == "solid" else attr(shade, "fill")
        if pattern not in ("clear", "nil", "solid"):
            return {"back": None}  # a pattern: who knows
        color = hex_color(value)
        return {"back": color} if color else {"back": None} if attr(shade, "themeFill") else {}

    def _looks(self, props) -> dict:
        """What decides whether words can be seen, as far as it is said here."""
        looks = {}
        for p in props if props is not None else ():
            name = name_of(p)
            if name in ("vanish", "specVanish"):
                looks["gone"] = on(p)
            elif name == "color":
                looks["ink"] = hex_color(attr(p, "val"))
            elif name == "sz" and re.fullmatch(r"\d+(\.\d+)?", attr(p, "val", "")):
                looks["size"] = float(attr(p, "val")) / 2
            elif name == "highlight" and attr(p, "val") not in ("none", "white"):
                looks["back"] = None
            elif name == "shd":
                looks.update(self._fill(props))
        return looks

    def _of_style(self, style: str | None, what: str) -> dict | int | None:
        """A style's looks with those it builds on, or the nearest other value."""
        looks, seen_styles = {}, set()
        while style in self._styles and style not in seen_styles:
            seen_styles.add(style)
            found = self._styles[style]
            if what == "looks":
                looks = {**found["looks"], **looks}
            elif found[what] is not None:
                return found[what]
            style = found["based"]
        return looks if what == "looks" else None

    def _run(self, run, looks: dict) -> str:
        props = child(run, "rPr")
        style = child(props, "rStyle")
        looks = {**looks, **(self._of_style(attr(style, "val"), "looks") if style is not None else {}), **self._looks(props)}
        if looks.get("gone"):  # and with it all that hangs on it: boxes, notes, pictures
            self._hidden = self._hidden or any((t.text or "").strip() for t in every(run, "t")) \
                or any(True for _ in every(run, "footnoteReference", "endnoteReference"))
            return ""
        text = self._in_run(run)
        if text.strip() and (looks.get("size", 11) < SMALLEST_PT
                             or unseen_ink(looks.get("ink"), looks.get("back", WHITE))):
            self._hidden = True
            return ""
        return text

    def _in_run(self, run) -> str:
        out = []
        for e in run:
            name = name_of(e)
            if name == "t":
                out.append(seen(e.text or ""))
            elif name in ("tab", "ptab"):
                out.append("\t")
            elif name in ("br", "cr"):
                out.append("\n")
            elif name == "noBreakHyphen":
                out.append("-")
            elif name in ("footnoteReference", "endnoteReference"):
                self._notes.append((name[:-9], attr(e, "id", "")))
                out.append(f"[{len(self._notes)}]")
            elif name == "AlternateContent":
                chosen = child(e, "Choice") if child(e, "Choice") is not None else child(e, "Fallback")
                out.append(self._in_run(chosen) if chosen is not None else "")
            elif name in ("drawing", "pict", "object"):
                boxes = list(every(e, "txbxContent"))
                if not boxes:
                    self._pictures += 1
                for box in boxes:
                    filled = any(name_of(s) in ("solidFill", "gradFill", "blipFill", "pattFill") for p in every(e, "spPr") for s in p) \
                        or any(attr(s, "fillcolor") or attr(s, "fillRef") for s in every(e, "shape", "rect", "roundrect")) \
                        or any(attr(s, "idx", "0") != "0" for s in every(e, "fillRef"))
                    self._boxes.append(self._blocks(box, None if filled else WHITE))
        return "".join(out)

    def _inline(self, element, looks: dict) -> str:
        out = []
        for e in element:
            name = name_of(e)
            if name == "r":
                out.append(self._run(e, looks))
            elif name in ("del", "moveFrom"):
                self._hidden = self._hidden or any((t.text or "").strip() for t in every(e, "delText", "t"))
            elif name in ("oMath", "oMathPara"):
                out.append(seen("".join(t.text or "" for t in every(e, "t"))))
            elif name == "AlternateContent":
                chosen = child(e, "Choice") if child(e, "Choice") is not None else child(e, "Fallback")
                out.append(self._inline(chosen, looks) if chosen is not None else "")
            elif name in ("hyperlink", "ins", "smartTag", "sdt", "sdtContent", "fldSimple", "moveTo", "dir", "bdo", "customXml"):
                out.append(self._inline(e, looks))
        return "".join(out)

    def _paragraph(self, element, back) -> str:
        props = child(element, "pPr")
        style = attr(child(props, "pStyle"), "val") if child(props, "pStyle") is not None else None
        looks = {"back": back, **self._default, **self._of_style(style, "looks"), **self._fill(props)}
        outside, self._boxes = self._boxes, []
        text = self._inline(element, looks)
        boxes, self._boxes = self._boxes, outside
        counted = child(props, "numPr")
        if counted is None:
            counted = self._of_style(style, "number")
        if counted is not None and child(counted, "numId") is not None:
            level = child(counted, "ilvl")
            text = self._numbers.before(attr(child(counted, "numId"), "val"),
                                        int(attr(level, "val", "0")) if level is not None else None, style) + text \
                if text.strip() else text
        outline = child(props, "outlineLvl")
        level = int(attr(outline, "val", "9")) + 1 if outline is not None else self._of_style(style, "level")
        if text.strip():
            text = heading(text, level) if level is not None and level < 10 else text + "\n"
        else:
            text = ""
        return text + "".join(boxes)

    def _table(self, table, back) -> str:
        style = child(child(table, "tblPr"), "tblStyle")
        if style is not None and self._of_style(attr(style, "val"), "shaded"):
            back = None  # its rows have colours of their own
        out = []
        for row in self._inside(table, "tr"):
            props = child(row, "trPr")
            if child(props, "del") is not None or child(props, "hidden") is not None and on(child(props, "hidden")):
                self._hidden = True
                continue
            out.append(as_row([self._blocks(cell, self._fill(child(cell, "tcPr")).get("back", back))
                               for cell in self._inside(row, "tc")]))
        return "".join(out)

    def _inside(self, element, name: str):
        """The rows of a table or the cells of a row, also those in a form field."""
        for e in element:
            if name_of(e) == name:
                yield e
            elif name_of(e) in ("sdt", "sdtContent", "customXml", "ins"):
                yield from self._inside(e, name)

    def _blocks(self, element, back=WHITE) -> str:
        out = []
        for e in element:
            name = name_of(e)
            if name == "p":
                out.append(self._paragraph(e, back))
            elif name == "tbl":
                out.append(self._table(e, back))
            elif name in ("sdt", "sdtContent", "customXml", "ins", "moveTo"):
                out.append(self._blocks(e, back))
            elif name in ("del", "moveFrom"):
                self._hidden = True
        return "".join(out)

    def _edges(self, root) -> set[str]:
        """The headers and footers that some page shows."""
        settings, names = self._member("settings.xml"), self._targets
        two_sided = settings is not None and (even := child(settings, "evenAndOddHeaders")) is not None and on(even)
        used, latest = set(), {}  # a section without one of its own takes over the one before
        for section in every(root, "sectPr"):
            first = child(section, "titlePg")
            for e in every(section, "headerReference", "footerReference"):
                latest[name_of(e), attr(e, "type", "default")] = names.get(attr(e, "id"), ("", ""))[1]
            for (_, kind), name in latest.items():
                if kind == "default" or kind == "even" and two_sided or kind == "first" and first is not None and on(first):
                    used.add(name)
        return used

    def read(self) -> dict:
        root = fromstring(self._pack.read(self._main))
        back = None if child(root, "background") is not None else WHITE
        text = self._blocks(child(root, "body"), back)
        notes = {kind: {attr(n, "id"): n for n in tree} for kind in ("footnote", "endnote")
                 if (tree := self._member(f"{kind}s.xml")) is not None}
        at = 0
        while at < len(self._notes):  # a note may hold another
            kind, number = self._notes[at]
            at += 1
            note = notes.get(kind, {}).get(number)
            text += f"{kind.capitalize()} {at}: {one_line(self._blocks(note)) if note is not None else ''}\n"
        edges = []
        self._targets = targets(self._pack, self._main)
        used, unused = self._edges(root), []
        edge_parts = {name: kind for kind, name in self._targets.values() if kind in ("header", "footer") and name in self._pack}
        for name in self._pack.names:  # one that nothing points to is still in the file
            if left := re.fullmatch(re.escape(self._folder) + r"/(header|footer)\d*\.xml", name):
                edge_parts.setdefault(name, left[1])
        for name, kind in sorted(edge_parts.items()):
            if name not in used:
                unused += [t.text or "" for t in every(fromstring(self._pack.read(name)), "t")]
                continue
            line = one_line(self._blocks(fromstring(self._pack.read(name))))
            if line and (kind, line) not in edges:
                edges.append((kind, line))
        text += "".join(f"{kind.capitalize()}: {line}\n" for kind, line in edges)
        # Word leaves copies of a header in ordinary files; only other words are worth telling.
        self._hidden = self._hidden or not set(" ".join(unused).split()) <= set(text.split())
        comments = self._member("comments.xml")
        hidden = self._hidden or comments is not None and any(True for _ in every(comments, "comment"))
        return with_headings("docx", in_parts(text), hidden, self._pictures)


# Excel

_NOT_WORKED_OUT = re.compile(rb"</f>\s*(?:<v\s*/>|<v>\s*</v>)?\s*</c>|<f[^>]*/>\s*(?:<v\s*/>|<v>\s*</v>)?\s*</c>")
NO_RESULT = "[Some cells of this sheet hold formulas with no saved result, and are left empty.]\n"


def _shown(value, how: str) -> str:
    if isinstance(value, bool):
        return str(value).upper()
    if isinstance(value, datetime):
        return value.strftime("%Y-%m-%d") if value.time() == time() else value.strftime("%Y-%m-%d %H:%M")
    if isinstance(value, date):
        return value.isoformat()
    if isinstance(value, (int, float)):
        return f"{value * 100:.10g}%" if how.endswith("%") else f"{value:.15g}" if isinstance(value, float) else str(value)
    return one_line(seen(str(value)))


def _sheet_color(color) -> tuple | None:
    if color is None:
        return None
    if color.type == "rgb":
        return hex_color(str(color.rgb)[-6:])
    if color.type == "theme" and color.theme == 0 and abs(color.tint or 0) < 0.1 or color.type == "indexed" and color.indexed in (1, 9):
        return WHITE
    return None


def _unseen_cell(cell, coloured: bool) -> bool:
    font, fill = cell.font, cell.fill
    if (font.sz or 11) < SMALLEST_PT or cell.number_format.replace(" ", "") == ";;;":
        return True
    if coloured:
        return False
    back = WHITE if fill.fill_type is None else _sheet_color(fill.fgColor) if fill.fill_type == "solid" else None
    return unseen_ink(_sheet_color(font.color), back)


def read_workbook(pack: Pack, data: bytes) -> dict:
    book = openpyxl.load_workbook(io.BytesIO(data), data_only=True, keep_links=False)
    hidden = any("/comments" in name or "/threadedComments" in name for name in pack.names)
    parts, headings = [], []
    for sheet in book.worksheets:
        if sheet.sheet_state != "visible":
            hidden = True
            continue
        gone = {n for d in sheet.column_dimensions.values() if d.hidden for n in range(d.min or 1, min(d.max or d.min or 1, 16384) + 1)}
        coloured = bool(sheet.tables) or len(sheet.conditional_formatting) > 0
        unseen: dict[tuple, bool] = {}
        by_row: dict[int, dict[int, str]] = {}
        for (row, column), cell in sorted(sheet._cells.items()):
            if cell.value is None or cell.value == "":
                continue
            look = cell.style_id
            if look not in unseen:
                unseen[look] = _unseen_cell(cell, coloured)
            if unseen[look] or column in gone or sheet.row_dimensions[row].hidden:
                hidden = True
                continue
            by_row.setdefault(row, {})[column] = _shown(cell.value, cell.number_format)

        def lines(by_row=by_row, gone=gone):
            for row, cells in by_row.items():
                line, last = [], 0
                for column, text in cells.items():
                    empty = sum(n not in gone for n in range(last + 1, column)) if column - last < 50 else 50
                    line += [""] * empty if empty <= 20 else ["..."]
                    line.append(text)
                    last = column
                yield row, " | ".join(line) + "\n"
        name = one_line(seen(sheet.title))
        its = sheet_parts(name, lines())
        source = getattr(sheet, "_rels_path", None) or _sheet_file(pack, sheet.title)
        if source and _NOT_WORKED_OUT.search(pack.read(source)):
            its = its or [[f"sheet {name}", "", None]]
            its[0][1] = NO_RESULT + its[0][1]
        parts += its
        if its:
            headings.append([name, its[0][0]])
    document = with_headings("xlsx", parts, hidden, sum(name.startswith(("xl/media/", "xl/charts/chart")) for name in pack.names))
    document["headings"] = headings
    return document


def _sheet_file(pack: Pack, title: str) -> str | None:
    """Where in the file a sheet is kept."""
    book = next((name for kind, name in targets(pack, "").values() if kind == "officeDocument"), "")
    at = targets(pack, book)
    for sheet in every(fromstring(pack.read(book)), "sheet"):
        if attr(sheet, "name") == title:
            ids = [value for key, value in sheet.attrib.items() if key.endswith("}id")]
            name = at.get(ids[0], ("", ""))[1] if ids else ""
            return name if name in pack else None
    return None


# PowerPoint

class Slides:
    def __init__(self, pack: Pack, main: str):
        self._pack, self._main = pack, main
        self._hidden, self._pictures = False, 0

    def _text(self, body, back) -> str:
        out = []
        for paragraph in (p for p in body if name_of(p) == "p"):
            line = []
            for e in paragraph:
                name = name_of(e)
                if name == "br":
                    line.append("\n")
                if name not in ("r", "fld"):
                    continue
                text = seen("".join(t.text or "" for t in e if name_of(t) == "t"))
                props = child(e, "rPr")
                color = child(child(props, "solidFill"), "srgbClr")
                scheme = child(child(props, "solidFill"), "schemeClr")
                ink = hex_color(attr(color, "val")) if color is not None \
                    else WHITE if scheme is not None and attr(scheme, "val") in ("bg1", "lt1") and not len(scheme) else None
                size = int(attr(props, "sz", "1800") or 1800) / 100 if props is not None else 18
                if text.strip() and (size < SMALLEST_PT or unseen_ink(ink, back)):
                    self._hidden = True
                    continue
                line.append(text)
            if "".join(line).strip():
                out.append("".join(line) + "\n")
        return "".join(out)

    @staticmethod
    def _fill(shape) -> tuple | None | bool:
        """A shape's own colour: None when it is no plain one, False for none."""
        props = child(shape, "spPr")
        if props is None:
            props = child(shape, "tcPr")
        for e in props if props is not None else ():
            if name_of(e) == "solidFill":
                return hex_color(attr(child(e, "srgbClr"), "val")) if child(e, "srgbClr") is not None else None
            if name_of(e) in ("gradFill", "blipFill", "pattFill", "grpFill"):
                return None
            if name_of(e) == "noFill":
                return False
        filled = child(child(shape, "style"), "fillRef")
        return None if filled is not None and attr(filled, "idx", "0") != "0" else False

    @staticmethod
    def _numbers_of(place, *wanted: tuple[str, str]) -> list[int] | None:
        found = [child(place, name) for name, _ in wanted]
        return None if None in found else [int(attr(e, a, "0")) for e, (_, a) in zip(found, wanted)]

    def _outside(self, shape, scale: tuple) -> bool:
        """It lies beside the slide, where nobody sees it."""
        place = child(shape, "xfrm") if child(shape, "xfrm") is not None else child(child(shape, "spPr"), "xfrm")
        at = self._numbers_of(place, ("off", "x"), ("off", "y"), ("ext", "cx"), ("ext", "cy"))
        if at is None:
            return False
        by_x, to_x, by_y, to_y = scale
        x, y, wide, high = at[0] * by_x + to_x, at[1] * by_y + to_y, at[2] * by_x, at[3] * by_y
        return x >= self._size[0] or y >= self._size[1] or x + wide <= 0 or y + high <= 0

    def _scale_in(self, group, scale: tuple) -> tuple:
        """How places inside a group count on the slide: a group has measures of its own."""
        at = self._numbers_of(child(child(group, "grpSpPr"), "xfrm"), ("off", "x"), ("off", "y"), ("ext", "cx"), ("ext", "cy"),
                              ("chOff", "x"), ("chOff", "y"), ("chExt", "cx"), ("chExt", "cy"))
        if at is None:
            return scale
        x, y, wide, high, in_x, in_y, in_wide, in_high = at
        by_x, by_y = wide / in_wide if in_wide else 1, high / in_high if in_high else 1
        return (scale[0] * by_x, scale[0] * (x - in_x * by_x) + scale[1],
                scale[2] * by_y, scale[2] * (y - in_y * by_y) + scale[3])

    def _shapes(self, tree, back, scale: tuple = (1, 0, 1, 0)) -> str:
        out = []
        for e in tree:
            name = name_of(e)
            if name == "AlternateContent":
                chosen = child(e, "Choice") if child(e, "Choice") is not None else child(e, "Fallback")
                out.append(self._shapes(chosen, back, scale) if chosen is not None else "")
                continue
            if name not in ("sp", "grpSp", "graphicFrame", "pic", "cxnSp"):
                continue
            said = next(every(e, "cNvPr"), None)
            if (said is not None and attr(said, "hidden", "0") in ("1", "true")) or name != "grpSp" and self._outside(e, scale):
                self._hidden = self._hidden or any((t.text or "").strip() for t in every(e, "t"))
                continue
            if name == "pic":
                self._pictures += 1
            elif name == "grpSp":
                out.append(self._shapes(e, back, self._scale_in(e, scale)))
            elif name == "graphicFrame":
                table = next(every(e, "tbl"), None)
                if table is None:
                    self._pictures += 1  # a chart or a drawing
                for row in (r for r in table if name_of(r) == "tr") if table is not None else ():
                    out.append(as_row([self._text(child(cell, "txBody"), None) if child(cell, "txBody") is not None else ""
                                       for cell in row if name_of(cell) == "tc"]))
            elif child(e, "txBody") is not None:
                fill = self._fill(e)
                text = self._text(child(e, "txBody"), back if fill is False else fill)
                place = next(every(e, "ph"), None)
                is_title = place is not None and attr(place, "type") in ("title", "ctrTitle")
                out.append(heading(text) if is_title and text.strip() else text)
        return "".join(out)

    def _behind(self, slide, name: str) -> tuple | None:
        """What is behind the words: white only when nothing else is there."""
        at, trees = name, [slide]
        for kind in ("slideLayout", "slideMaster"):
            at = next((target for k, target in targets(self._pack, at).values() if k == kind), None)
            if at is None or at not in self._pack:
                break
            trees.append(fromstring(self._pack.read(at)))
        for tree in trees:
            for e in every(tree, "sp", "pic", "graphicFrame"):
                if name_of(e) == "pic" or name_of(e) == "sp" and self._fill(e) not in (False, WHITE):
                    return None
        for tree in trees:
            ground = next(every(tree, "bg"), None)
            if ground is not None:
                color = next(every(ground, "srgbClr"), None)
                scheme = next(every(ground, "schemeClr"), None)
                if any(True for _ in every(ground, "gradFill", "blipFill", "pattFill")):
                    return None
                if color is not None:
                    return hex_color(attr(color, "val"))
                return WHITE if scheme is not None and attr(scheme, "val") in ("bg1", "lt1") and self._light() else None
        return WHITE

    def _light(self) -> bool:
        """The first colour of the theme is white, as it mostly is."""
        for name in self._pack.names:
            if re.fullmatch(r"ppt/theme/theme\d+\.xml", name):
                first = next(every(fromstring(self._pack.read(name)), "lt1"), None)
                value = None if first is None else attr(first[0], "lastClr") or attr(first[0], "val") if len(first) else None
                if hex_color(value) != WHITE:
                    return False
        return True

    def read(self) -> dict:
        root = fromstring(self._pack.read(self._main))
        size = child(root, "sldSz")
        self._size = (int(attr(size, "cx", "9144000")), int(attr(size, "cy", "6858000"))) if size is not None else (9144000, 6858000)
        at, parts = targets(self._pack, self._main), []
        listed = child(root, "sldIdLst")
        for number, entry in enumerate(listed if listed is not None else (), 1):
            ids = [value for key, value in entry.attrib.items() if key.endswith("}id")]
            name = at[ids[0]][1]
            slide = fromstring(self._pack.read(name))
            if attr(slide, "show", "1") in ("0", "false"):
                self._hidden = True
                parts.append([f"slide {number}", "[This slide is hidden and is left out.]\n", None])
                continue
            text = self._shapes(next(every(slide, "spTree")), self._behind(slide, name))
            for kind, other in targets(self._pack, name).values():
                if kind == "notesSlide" and other in self._pack:
                    for shape in every(fromstring(self._pack.read(other)), "sp"):
                        place = next(every(shape, "ph"), None)
                        if place is not None and attr(place, "type") == "body" and child(shape, "txBody") is not None:
                            notes = self._text(child(shape, "txBody"), None)
                            text += f"Notes: {notes}" if notes.strip() else ""
                if kind == "comments":
                    self._hidden = True
            parts.append([f"slide {number}", text, None])
        return with_headings("pptx", parts, self._hidden, self._pictures)


def warm_up() -> None:
    """Has openpyxl fetch whatever it loads only when first used, by reading a
    workbook with one cell."""
    space, office = "http://schemas.openxmlformats.org/", "officeDocument/2006/relationships"
    main = f'xmlns="{space}spreadsheetml/2006/main"'
    rels = f'<Relationships xmlns="{space}package/2006/relationships"><Relationship Id="r" Type="{space}{office}/%s" Target="%s"/></Relationships>'
    kind = "application/vnd.openxmlformats-officedocument.spreadsheetml"
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w") as pack:
        for name, body in (
                ("[Content_Types].xml", f'<Types xmlns="{space}package/2006/content-types"><Override PartName="/w.xml" '
                                        f'ContentType="{kind}.sheet.main+xml"/><Override PartName="/s.xml" '
                                        f'ContentType="{kind}.worksheet+xml"/></Types>'),
                ("_rels/.rels", rels % ("officeDocument", "w.xml")), ("_rels/w.xml.rels", rels % ("worksheet", "s.xml")),
                ("w.xml", f'<workbook {main}><sheets><sheet name="A" sheetId="1" xmlns:r="{space}{office}" r:id="r"/></sheets></workbook>'),
                ("s.xml", f'<worksheet {main}><sheetData><row r="1"><c r="A1"><v>1</v></c></row></sheetData></worksheet>')):
            pack.writestr(name, body)
    openpyxl.load_workbook(out, data_only=True)
