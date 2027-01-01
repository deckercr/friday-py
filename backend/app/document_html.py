"""Reads web pages, and the books (EPUB) made of them. Nothing a page points to
is ever fetched. Loaded by document_worker.py only."""
import posixpath
import re
from functools import lru_cache
from html.parser import HTMLParser
from urllib.parse import unquote

from defusedxml.ElementTree import fromstring

from document_common import LOCKED, SMALLEST_PT, WHITE, Pack, Refused, as_row, heading, hex_color, in_parts, one_line, seen, unseen_ink, with_headings

_VOID = {"area", "base", "br", "col", "embed", "hr", "img", "input", "link", "meta", "source", "track", "wbr"}
_NO_WORDS = {"script", "style", "template", "noscript", "head", "svg", "math", "iframe", "object", "audio", "video", "canvas"}
_BLOCKS = {"address", "article", "aside", "blockquote", "body", "dd", "details", "div", "dl", "dt", "fieldset", "figcaption",
           "figure", "footer", "form", "h1", "h2", "h3", "h4", "h5", "h6", "header", "html", "li", "main", "nav", "ol", "p", "pre",
           "section", "summary", "table", "tbody", "tfoot", "thead", "ul", "option", "caption"}
_CLOSED_BY = {"li": {"li"}, "dt": {"dt", "dd"}, "dd": {"dt", "dd"}, "td": {"td", "th"}, "th": {"td", "th"},
              "tr": {"tr", "td", "th"}, "option": {"option"}, "tbody": {"tr", "td", "th", "thead", "tbody"}}
_KEEPS = {"li": {"ul", "ol"}, "dt": {"dl"}, "dd": {"dl"}, "td": {"table"}, "th": {"table"}, "tr": {"table"}, "option": {"select"},
          "tbody": {"table"}}
_NAMED = {"white": WHITE, "snow": (255, 250, 250), "ivory": (255, 255, 240), "black": (0, 0, 0)}
_RULE = re.compile(r"([^{}]+)\{([^{}]*)\}")
_SIMPLE = re.compile(r"[\w-]*(?:[.#][\w-]+)*")


_BASE_PT = 12.0
_SIZES = {"px": 0.75, "%": 0.01}
_SIZE_WORDS = {"xx-small", "x-small", "small", "medium", "large", "x-large", "xx-large", "xxx-large", "initial"}


def _color(value: str) -> tuple | None:
    value = value.strip().lower()
    if value in _NAMED:
        return _NAMED[value]
    short = re.match(r"#([0-9a-f])([0-9a-f])([0-9a-f])\b", value)
    if short:
        return tuple(int(c * 2, 16) for c in short.groups())
    if value.startswith("#"):
        return hex_color(value[:7])
    parts = re.match(r"rgba?\(\s*(\d+)[\s,]+(\d+)[\s,]+(\d+)", value)
    return tuple(min(255, int(c)) for c in parts.groups()) if parts else None


def _says(style: str) -> dict:
    """What a style says about whether words can be seen."""
    looks, said = {}, {}
    for line in style.split(";"):
        name, _, value = line.partition(":")
        said[name.strip().lower()] = value.replace("!important", "").strip().lower()
    if "display" in said:
        looks["none"] = said["display"] == "none"
    if "visibility" in said:
        looks["veiled"] = said["visibility"] in ("hidden", "collapse")
    opacity = re.fullmatch(r"(\d+\.?\d*|\.\d+)(%?)", said.get("opacity", ""))
    if opacity:
        looks["opacity"] = min(1.0, float(opacity[1]) / (100 if opacity[2] else 1))
    size = said.get("font-size", "")
    number = re.fullmatch(r"(\d+\.?\d*|\.\d+)(px|pt|em|rem|%)?", size)
    if number:
        looks["size"] = (float(number[1]) * _SIZES.get(number[2], 1), number[2] if number[2] == "rem" else number[2] in ("em", "%"))
    elif size in _SIZE_WORDS:
        looks["size"] = (_BASE_PT, False)
    if said.get("position") in ("absolute", "fixed") and any(
            re.match(r"-\d{3,}", said.get(side, "")) for side in ("left", "top", "right")) or re.match(r"-\d{4}", said.get("text-indent", "")):
        looks["away"] = True
    if "color" in said:
        looks["ink"] = _color(said["color"])
    ground = said.get("background-color", said.get("background", ""))
    if ground and ground not in ("transparent", "none", "inherit", "initial"):
        looks["back"] = None if "url(" in ground or "gradient" in ground else _color(ground)
    return looks


@lru_cache(maxsize=64)  # the chapters of a book share theirs
def _rules_of(css: str) -> list[tuple[str, set, dict]]:
    rules = []
    css = re.sub(r"/\*.*?\*/", "", css, flags=re.DOTALL)
    css = re.sub(r"@[^{};]*\{(?:[^{}]*\{[^{}]*\})*[^{}]*\}|@[^{};]*;", "", css)  # for print, for phones
    for selectors, style in _RULE.findall(css):
        looks = _says(style)
        for selector in selectors.split(",") if looks else ():
            steps = selector.replace(">", " ").split()
            last = steps[-1] if steps else ""
            if not _SIMPLE.fullmatch(last) or not last:
                continue
            tag = re.match(r"[\w-]*", last)[0].lower()
            # Only for an element inside another: what it hides isn't sure.
            sure = looks if len(steps) == 1 else {"back": None} if "back" in looks else {}
            rules.append((tag, set(re.findall(r"[.#][\w-]+", last)), sure))
    return rules


def _for_screen(media: str) -> bool:
    """Any of its kinds can be a screen; what else it asks for, such as a width, isn't known here."""
    for kind in media.lower().split(","):
        said = re.match(r"\s*(not\s|only\s)?\s*([a-z]*)", kind)
        screen = said[2] in ("", "all", "screen")
        if screen != ((said[1] or "").strip() == "not"):
            return True
    return False


class Styles(HTMLParser):
    """Gathers the styles of a page before its words are read: one further down
    counts for what stands above it too."""

    def __init__(self, sheet=None):
        super().__init__(convert_charrefs=True)
        self.css, self.far, self.tags = [], False, set()  # far: a style sheet that can't be read
        self._sheet, self._inside = sheet or (lambda href: None), False

    def handle_starttag(self, tag: str, attrs: list) -> None:
        attributes = dict(attrs)
        self.tags.add(tag)
        on_screen = _for_screen(attributes.get("media") or "")
        self._inside = tag == "style" and on_screen
        if tag == "link" and "stylesheet" in (attributes.get("rel") or "").lower() and on_screen:
            css = self._sheet(attributes.get("href") or "")
            self.far = self.far or css is None
            self._add(css or "")

    def handle_startendtag(self, tag: str, attrs: list) -> None:
        self.handle_starttag(tag, attrs)
        self._inside = False

    def handle_endtag(self, tag: str) -> None:
        self._inside = False

    def handle_data(self, data: str) -> None:
        if self._inside:
            self._add(data)

    def _add(self, css: str) -> None:
        self.css.append(css)
        self.far = self.far or "@import" in css.lower()  # not read either


class Page(HTMLParser):
    def __init__(self, css: list[str], far_styles: bool):
        super().__init__(convert_charrefs=True)
        self.hidden, self.pictures, self.title = False, 0, ""
        self._rules = [rule for sheet in css for rule in _rules_of(sheet)]
        self._said: dict[tuple, dict] = {}  # what the rules say, by tag, classes and id
        self._open: list[dict] = []
        self._root_pt = _BASE_PT
        self._out: list[list[str]] = [[]]  # the page, and in it the cell being read
        self._rows: list[list[str]] = []
        self._far = far_styles

    def _looks(self, tag: str, attributes: dict) -> dict:
        marks = {f".{name}" for name in (attributes.get("class") or "").split()} | {f"#{attributes.get('id')}"}
        looks = {"none": "hidden" in attributes or tag == "dialog" and "open" not in attributes}
        key = (tag, frozenset(marks))
        if key not in self._said:
            self._said[key] = {}
            for of, needed, said in self._rules:
                if (not of or of == tag) and needed <= marks:
                    self._said[key].update(said)
        looks.update(self._said[key])
        if attributes.get("bgcolor"):
            looks["back"] = _color(attributes["bgcolor"])
        if tag == "font" and attributes.get("color"):
            looks["ink"] = _color(attributes["color"])
        looks.update(_says(attributes.get("style") or ""))
        return looks

    def handle_starttag(self, tag: str, attrs: list) -> None:
        attributes = dict(attrs)
        if tag == "body" and self._far:
            self._open.append({"tag": "", "back": None})
        if tag in _CLOSED_BY:
            self._close_open(_CLOSED_BY[tag], _KEEPS[tag])
        elif tag in _BLOCKS:
            self._close_open({"p"}, {"td", "th", "table", "div", "li", "button"})
        above = self._open[-1] if self._open else {}
        own = self._looks(tag, attributes)
        looks = {**{"back": WHITE}, **above, **own, "tag": tag}
        # Nothing inside brings these back; the other two hold until something inside says otherwise.
        looks["opacity"] = above.get("opacity", 1.0) * own.get("opacity", 1.0)
        looks["lost"] = bool(above.get("lost") or own.get("none") or own.get("away")) or looks["opacity"] < 0.12  # as unseen_ink has it
        looks["pt"] = above.get("pt", _BASE_PT)
        if "size" in own:  # a share of the size around it, or of the page's, or a size of its own
            size, of = own["size"]
            looks["pt"] = size * (self._root_pt if of == "rem" else looks["pt"] if of else 1)
        if tag == "html":
            self._root_pt = looks["pt"]
        looks["gone"] = looks["lost"] or bool(looks.get("veiled")) or looks["pt"] < SMALLEST_PT
        looks["silent"] = bool(above.get("silent") or tag in _NO_WORDS)
        if tag in ("img", "svg", "canvas", "object") and not looks["gone"] and not above.get("silent"):
            self.pictures += 1
        if tag == "br":
            self._put("\n")
        if tag in _VOID:
            return
        self._open.append(looks)
        if tag in ("table", *_BLOCKS):
            self._put_line()
        if tag == "tr":
            self._rows.append([])
        if tag in ("td", "th"):
            self._out.append([])
        if tag == "li":
            self._put("- ")
        if re.fullmatch("h[1-6]", tag):
            self._out.append([])

    def handle_startendtag(self, tag: str, attrs: list) -> None:
        self.handle_starttag(tag, attrs)
        if tag not in _VOID:
            self.handle_endtag(tag)

    def _close_open(self, tags: set, until: set) -> None:
        """Ends what the writer of the page left open."""
        for at in range(len(self._open) - 1, -1, -1):
            tag = self._open[at]["tag"]
            if tag in until:
                break
            if tag in tags:
                while len(self._open) > at:
                    self._end(self._open.pop()["tag"])

    def handle_endtag(self, tag: str) -> None:
        if not any(e["tag"] == tag for e in self._open):
            if tag == "p":
                self._put_line()
            return
        while self._open:
            last = self._open.pop()["tag"]
            self._end(last)
            if last == tag:
                break

    def _end(self, tag: str) -> None:
        if tag in ("td", "th"):
            cell = self._taken()
            if self._rows:
                self._rows[-1].append(cell)
        elif tag == "tr" and self._rows:
            self._put(as_row(self._rows.pop()))
        elif re.fullmatch("h[1-6]", tag):
            text = self._taken()
            self._put(heading(text, int(tag[1])) if text.strip() else "")
        elif tag in _BLOCKS:
            self._put_line()

    def _taken(self) -> str:
        return "".join(self._out.pop()) if len(self._out) > 1 else ""

    def _put(self, text: str) -> None:
        if text:
            self._out[-1].append(text)

    def _put_line(self) -> None:
        if self._out[-1] and not self._out[-1][-1].endswith("\n") and self._out[-1][-1] != "- ":
            self._put("\n")

    def handle_data(self, data: str) -> None:
        tags = [e["tag"] for e in self._open]
        if tags and tags[-1] == "title" and "svg" not in tags:
            self.title += data
            return
        now = self._open[-1] if self._open else {}
        text = seen(data)
        if now.get("silent"):
            return
        if text.strip() and (now.get("gone") or unseen_ink(now.get("ink"), now.get("back", WHITE))):
            self.hidden = True
            return
        if now.get("gone"):
            return
        if "pre" not in tags:
            text = re.sub(r"\s+", " ", text)
            if not self._out[-1] or self._out[-1][-1][-1:] in "\n ":
                text = text.lstrip(" ")
        self._put(text)

    def text(self) -> str:
        while self._open:
            self._end(self._open.pop()["tag"])
        return re.sub(r" +\n", "\n", "".join(self._out[0]))


def _read(html: str, sheet=None) -> Page:
    """`sheet` gives the style sheet of a name, or None when it isn't there."""
    styles = Styles(sheet)
    styles.feed(html)
    styles.close()
    page = Page(styles.css, styles.far)
    if "html" not in styles.tags:  # there all the same, and styles may speak of them
        page.feed("<html>" if "body" in styles.tags else "<html><body>")
    page.feed(html)
    page.close()
    return page


def read_html(html: str) -> dict:
    page = _read(html)
    text = page.text()
    title = one_line(seen(page.title))
    return with_headings("html", in_parts((title + "\n" if title else "") + text), page.hidden, page.pictures)


def read_epub(pack: Pack) -> dict:
    def local(element) -> str:
        return element.tag.rpartition("}")[2] if isinstance(element.tag, str) else ""
    container = fromstring(pack.read("META-INF/container.xml"))
    book = next(e.get("full-path") for e in container.iter() if local(e) == "rootfile")
    root = fromstring(pack.read(book))
    files = {e.get("id"): posixpath.normpath(posixpath.join(posixpath.dirname(book), unquote(e.get("href", ""))))
             for e in root.iter() if local(e) == "item"}
    chapters = [files[e.get("idref")] for e in root.iter() if local(e) == "itemref" and e.get("idref") in files]
    if "META-INF/encryption.xml" in pack:
        locked = {unquote(e.get("URI", "")) for e in fromstring(pack.read("META-INF/encryption.xml")).iter()
                  if local(e) == "CipherReference"}
        if locked & set(chapters):
            raise Refused(LOCKED)
    parts, hidden, pictures, sheets = [], False, 0, {}

    def sheet(href: str) -> str | None:
        """A style sheet in the book itself; any other is never looked for."""
        name = posixpath.normpath(posixpath.join(posixpath.dirname(chapter), unquote(href.partition("#")[0].partition("?")[0])))
        if name not in sheets:
            sheets[name] = pack.read(name).decode("utf-8", "replace") if name in pack else None
        return sheets[name]
    for chapter in chapters:
        if chapter in pack:
            page = _read(pack.read(chapter).decode("utf-8", "replace"), sheet)
            parts += in_parts(page.text())
            hidden, pictures = hidden or page.hidden, pictures + page.pictures
    parts = [[f"part {number}", text, None] for number, (_, text, _) in enumerate(parts, 1)]
    return with_headings("epub", parts, hidden, pictures)
