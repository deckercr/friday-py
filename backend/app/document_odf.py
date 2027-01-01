"""Reads OpenDocument texts, spreadsheets and presentations. Loaded by
document_worker.py only."""
import re

from defusedxml.ElementTree import fromstring

from document_common import (
    LOCKED, NO_DOCUMENT, SMALLEST_PT, WHITE, Pack, Refused, as_row, heading, hex_color, in_parts, joined, one_line, seen,
    sheet_parts, unseen_ink, with_headings)

_KINDS = {"text": "odt", "spreadsheet": "ods", "presentation": "odp"}
_MAX_REPEATED = 1000  # the same row again and again
_POINTS = {"pt": 1.0, "in": 72.0, "cm": 28.35, "mm": 2.835, "px": 0.75, "pc": 12.0}


def name_of(element) -> str:
    return element.tag.rpartition("}")[2] if isinstance(element.tag, str) else ""


def attr(element, name: str, default: str | None = None) -> str | None:
    """An attribute by its own name; those of a file never clash here."""
    for key, value in element.attrib.items():
        if key.rpartition("}")[2] == name:
            return value
    return default


def read_odf(pack: Pack, kind: str) -> dict:
    found = re.fullmatch(r"application/vnd\.oasis\.opendocument\.(text|spreadsheet|presentation)(?:-template|-master)?", kind)
    if found is None:
        raise Refused(NO_DOCUMENT)
    if "META-INF/manifest.xml" in pack and b"encryption-data" in pack.read("META-INF/manifest.xml"):
        raise Refused(LOCKED)
    return Reader(pack, _KINDS[found[1]]).read()


class Reader:
    def __init__(self, pack: Pack, kind: str):
        self._kind, self._hidden, self._pictures = kind, False, 0
        self._root = fromstring(pack.read("content.xml"))
        self._styles: dict[tuple[str, str], dict] = {}
        self._cells: dict = {}  # the looks of the cell being read
        self._painted = False  # some shape or page has a colour or a picture of its own
        for tree in ([fromstring(pack.read("styles.xml"))] if "styles.xml" in pack else []) + [self._root]:
            for style in tree.iter():
                if name_of(style) in ("style", "default-style"):
                    self._add_style(style)

    def _add_style(self, style) -> None:
        looks = {"parent": attr(style, "parent-style-name")}
        for props in style:
            for key, value in props.attrib.items():
                key = key.rpartition("}")[2]
                if key == "color":
                    looks["ink"] = hex_color(value)
                elif key == "background-color" and value != "transparent":
                    looks["back"] = hex_color(value)
                elif key == "font-size" and (size := re.fullmatch(r"([\d.]+)([a-z]{2})", value)):
                    looks["size"] = float(size[1]) * _POINTS.get(size[2], 1.0)
                elif key == "display":
                    looks["gone"] = value in ("none", "false")
                elif key == "visibility":
                    looks["gone"] = value in ("hidden", "collapse")
                elif key == "fill" and value not in ("none", "solid") or key == "fill-color" and hex_color(value) != WHITE:
                    self._painted = True
        self._styles[attr(style, "family", ""), attr(style, "name", "")] = looks

    def _looks(self, family: str, name: str | None, default: bool = True) -> dict:
        looks, before = dict(self._styles.get((family, ""), {})) if default else {}, set()
        chain = []
        while name and (family, name) in self._styles and name not in before:
            before.add(name)
            chain.append(self._styles[family, name])
            name = chain[-1]["parent"]
        for style in reversed(chain):
            looks.update(style)
        looks.pop("parent", None)
        return looks

    def _keep(self, text: str | None, looks: dict) -> str:
        text = re.sub(r"\s+", " ", seen(text or ""))
        if text.strip() and (looks.get("gone") or looks.get("size", 12) < SMALLEST_PT
                             or unseen_ink(looks.get("ink"), looks.get("back", WHITE))):
            self._hidden = True
            return ""
        return text

    def _inline(self, element, looks: dict) -> str:
        out = [self._keep(element.text, looks)]
        for e in element:
            name = name_of(e)
            if name in ("annotation", "hidden-text", "hidden-paragraph", "deletion"):
                self._hidden = True
            elif name == "s":
                out.append(" " * min(int(attr(e, "c", "1")), 100) if not looks.get("gone") else "")
            elif name == "tab":
                out.append("\t")
            elif name == "line-break":
                out.append("\n")
            elif name == "note":
                body = next((b for b in e if name_of(b) == "note-body"), None)
                out.append(f" [note: {one_line(self._blocks(body))}]" if body is not None else "")
            elif name in ("frame", "custom-shape", "rect", "g"):
                out.append(" " + one_line(self._drawn(e)) if name != "frame" or any(name_of(b) == "text-box" for b in e)
                           else self._drawn(e))
            elif name == "span":
                out.append(self._inline(e, {**looks, **self._looks("text", attr(e, "style-name"))}))
            elif name not in ("annotation-end", "ruby-text"):
                out.append(self._inline(e, looks))
            out.append(self._keep(e.tail, looks))
        return "".join(out)

    def _drawn(self, shape) -> str:
        """The words in a frame or shape; a picture is only counted."""
        names = {name_of(e) for e in shape}
        if "image" in names or "object" in names:
            self._pictures += 1
            return ""
        back = None if self._painted else WHITE
        return self._blocks(shape, back)

    def _paragraph(self, element, back) -> str:
        looks = {"back": back, **self._styles.get(("paragraph", ""), {}), **self._cells,
                 **self._looks("paragraph", attr(element, "style-name"), default=False)}
        return self._inline(element, looks).strip(" ")

    def _blocks(self, element, back=WHITE) -> str:
        out = []
        for e in element if element is not None else ():
            name = name_of(e)
            if name == "h":
                text = self._paragraph(e, back)
                out.append(heading(text, int(attr(e, "outline-level", "1"))) if text.strip() else "")
            elif name == "p":
                text = self._paragraph(e, back)
                out.append(text + "\n" if text.strip() else "")
            elif name in ("list", "list-item", "list-header"):
                inner = self._blocks(e, back)
                out.append("- " + inner if name == "list-item" and inner.strip() and not inner.startswith("- ") else inner)
            elif name == "table":
                for _, row in self._rows(e, back):
                    out.append(row)
            elif name == "tracked-changes":
                self._hidden = self._hidden or any(name_of(d) == "deletion" for d in e.iter())
            elif name == "section":
                if attr(e, "display") == "none" or self._looks("section", attr(e, "style-name")).get("gone"):
                    self._hidden = True
                else:
                    out.append(self._blocks(e, back))
            elif name in ("frame", "custom-shape", "g", "rect", "a"):
                out.append(self._drawn(e))
            elif name in ("index-body", "index-title", "table-of-content", "alphabetical-index", "illustration-index", "text-box",
                          "numbered-paragraph", "bibliography"):
                out.append(self._blocks(e, back))
        return "".join(out)

    def _rows(self, table, back=WHITE, sheet: bool = False):
        """(number, words) of each row that can be seen."""
        gone, column, number = set(), 0, 0
        for e in table.iter():
            if name_of(e) == "table-column":
                many = min(int(attr(e, "number-columns-repeated", "1")), 16384)
                if attr(e, "visibility", "visible") != "visible":
                    gone.update(range(column, column + many))
                column += many

        def rows(element, unseen: bool):
            for e in element:
                name = name_of(e)
                if name == "table-row":
                    yield e, unseen or attr(e, "visibility", "visible") != "visible"
                elif name in ("table-header-rows", "table-rows", "table-row-group"):
                    yield from rows(e, unseen or attr(e, "display") == "false")
        for row, unseen in rows(table, False):
            many = int(attr(row, "number-rows-repeated", "1"))
            cells, column = [], 0
            for cell in row:
                if name_of(cell) not in ("table-cell", "covered-table-cell"):
                    continue
                again = min(int(attr(cell, "number-columns-repeated", "1")), 16384 - column)
                text = self._cell(cell, back) if len(cell) else ""
                for place in range(column, column + again) if text.strip() else ():
                    if unseen or place in gone:
                        self._hidden = True
                shown = 0 if unseen else sum(place not in gone for place in range(column, column + again))
                cells += [text] * (shown if text.strip() else min(shown, 20))
                column += again
            line = (joined(cells) + "\n" if any(c.strip() for c in cells) else "") if sheet else as_row(cells)
            if line:
                for n in range(min(many, _MAX_REPEATED)):
                    yield number + n + 1, line
                if many > _MAX_REPEATED:
                    yield number + _MAX_REPEATED + 1, f"[The same row, {many - _MAX_REPEATED} more times.]\n"
            number += many

    def _cell(self, cell, back) -> str:
        looks = self._looks("table-cell", attr(cell, "style-name"))
        if attr(cell, "value-type") == "date" and attr(cell, "date-value"):
            text = self._keep(attr(cell, "date-value", "").replace("T00:00:00", "").replace("T", " "), looks)
            self._hidden = self._hidden or any(name_of(e) == "annotation" for e in cell)
            return text
        if any(name_of(e) == "annotation" for e in cell):
            self._hidden = True
        # What the cell says holds until a paragraph or some words say otherwise.
        outside, self._cells = self._cells, {key: value for key, value in looks.items() if key in ("ink", "size")}
        text = self._blocks(cell, looks.get("back", back))
        self._cells = outside
        return text

    def _sheets(self, body) -> dict:
        parts, headings = [], []
        for table in (t for t in body if name_of(t) == "table"):
            if self._looks("table", attr(table, "style-name")).get("gone"):
                self._hidden = True
                continue
            name = one_line(seen(attr(table, "name", "")))
            its = sheet_parts(name, self._rows(table, sheet=True))
            self._pictures += sum(name_of(e) in ("image", "object") for e in table.iter())
            parts += its
            if its:
                headings.append([name, its[0][0]])
        document = with_headings("ods", parts, self._hidden, self._pictures)
        document["headings"] = headings
        return document

    def _pages(self, body) -> dict:
        parts = []
        for number, page in enumerate((p for p in body if name_of(p) == "page"), 1):
            if self._looks("drawing-page", attr(page, "style-name")).get("gone"):
                self._hidden = True
                parts.append([f"slide {number}", "[This slide is hidden and is left out.]\n", None])
                continue
            text = ""
            for e in page:
                if name_of(e) == "notes":
                    notes = "".join(self._drawn(f) for f in e if name_of(f) == "frame")
                    text += f"Notes: {notes}" if notes.strip() else ""
                elif name_of(e) == "annotation":
                    self._hidden = True
                else:
                    words = self._blocks([e], None if self._painted else WHITE)
                    text += heading(words) if attr(e, "class") == "title" and words.strip() else words
            parts.append([f"slide {number}", text, None])
        return with_headings("odp", parts, self._hidden, self._pictures)

    def read(self) -> dict:
        body = next(e for e in self._root if name_of(e) == "body")[0]
        if self._kind == "ods":
            return self._sheets(body)
        if self._kind == "odp":
            return self._pages(body)
        text = self._blocks(body)
        return with_headings("odt", in_parts(text), self._hidden, self._pictures)
