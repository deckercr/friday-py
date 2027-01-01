"""Small Office, OpenDocument and EPUB files for the tests, built from strings."""
import io
import zipfile

W = 'xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"'
R = 'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"'
A = 'xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main"'
P = 'xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main"'
S = 'xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"'
RELS = 'xmlns="http://schemas.openxmlformats.org/package/2006/relationships"'
REL = "http://schemas.openxmlformats.org/officeDocument/2006/relationships/"
ODF = " ".join(f'xmlns:{short}="urn:oasis:names:tc:opendocument:xmlns:{name}:1.0"' for short, name in (
    ("office", "office"), ("text", "text"), ("table", "table"), ("style", "style"), ("draw", "drawing"),
    ("fo", "xsl-fo-compatible"), ("presentation", "presentation"), ("number", "datastyle"))) \
    + ' xmlns:dc="http://purl.org/dc/elements/1.1/"'


def zipped(members: dict, kind: int = zipfile.ZIP_DEFLATED) -> bytes:
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w", kind) as pack:
        for name, body in members.items():
            pack.writestr(name, body)
    return out.getvalue()


def _office(main: str, kind: str, members: dict) -> bytes:
    return zipped({
        "[Content_Types].xml": f'<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
                               f'<Override PartName="/{main}" ContentType="{kind}"/></Types>',
        "_rels/.rels": f'<Relationships {RELS}><Relationship Id="rId1" Type="{REL}officeDocument" Target="{main}"/>'
                       "</Relationships>", **members})


def docx(body: str, kind: str = "application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml",
         **more) -> bytes:
    styles = f"""<w:styles {W}>
      <w:style w:type="paragraph" w:styleId="H1"><w:name w:val="heading 1"/></w:style>
      <w:style w:type="paragraph" w:styleId="H2"><w:name w:val="heading 2"/><w:basedOn w:val="H1"/></w:style>
      <w:style w:type="character" w:styleId="Ghost"><w:name w:val="Ghost"/><w:rPr><w:vanish/></w:rPr></w:style>
      <w:style w:type="paragraph" w:styleId="Pale"><w:name w:val="Pale"/><w:rPr><w:color w:val="FFFFFF"/></w:rPr></w:style>
    </w:styles>"""
    members = {"word/document.xml": f"<w:document {W} {R} {A}><w:body>{body}</w:body></w:document>", "word/styles.xml": styles}
    return _office("word/document.xml", kind, {**members, **{f"word/{k}": v for k, v in more.get("parts", {}).items()}})


def run(text: str, props: str = "") -> str:
    return f'<w:r><w:rPr>{props}</w:rPr><w:t xml:space="preserve">{text}</w:t></w:r>'


def para(*runs: str, style: str = "", props: str = "") -> str:
    named = f'<w:pStyle w:val="{style}"/>' if style else ""
    return f"<w:p><w:pPr>{named}{props}</w:pPr>{''.join(r if r.startswith('<') else run(r) for r in runs)}</w:p>"


def word_table(*rows, cell_props: str = "") -> str:
    return "<w:tbl>" + "".join("<w:tr>" + "".join(
        f"<w:tc><w:tcPr>{cell_props}</w:tcPr>{c if c.startswith('<') else para(c)}</w:tc>" for c in row) + "</w:tr>"
        for row in rows) + "</w:tbl>"


def xlsx(sheets: list, formats: str = "", **more) -> bytes:
    """sheets: (name, state, xml inside the worksheet)."""
    named = "".join(f'<sheet name="{name}" sheetId="{n}" state="{state}" r:id="rId{n}"/>'
                    for n, (name, state, _) in enumerate(sheets, 1))
    rels = "".join(f'<Relationship Id="rId{n}" Type="{REL}worksheet" Target="worksheets/sheet{n}.xml"/>'
                   for n in range(1, len(sheets) + 1))
    styles = f"""<styleSheet {S}>
      <fonts count="2"><font><sz val="11"/><name val="Calibri"/></font>
        <font><sz val="11"/><color rgb="FFFFFFFF"/><name val="Calibri"/></font></fonts>
      <fills count="3"><fill><patternFill patternType="none"/></fill><fill><patternFill patternType="gray125"/></fill>
        <fill><patternFill patternType="solid"><fgColor rgb="FF203040"/></patternFill></fill></fills>
      <borders count="1"><border/></borders>
      <cellStyleXfs count="1"><xf numFmtId="0" fontId="0" fillId="0" borderId="0"/></cellStyleXfs>
      <cellXfs count="5"><xf numFmtId="0" fontId="0" fillId="0" borderId="0" xfId="0"/>
        <xf numFmtId="14" fontId="0" fillId="0" borderId="0" xfId="0" applyNumberFormat="1"/>
        <xf numFmtId="9" fontId="0" fillId="0" borderId="0" xfId="0" applyNumberFormat="1"/>
        <xf numFmtId="0" fontId="1" fillId="0" borderId="0" xfId="0" applyFont="1"/>
        <xf numFmtId="0" fontId="1" fillId="2" borderId="0" xfId="0" applyFont="1" applyFill="1"/></cellXfs>
    </styleSheet>"""
    parts = {f"xl/worksheets/sheet{n}.xml": f"<worksheet {S}>{xml}</worksheet>" for n, (_, _, xml) in enumerate(sheets, 1)}
    kind = "application/vnd.openxmlformats-officedocument.spreadsheetml."
    members = {
        "[Content_Types].xml": '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
                               '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
                               f'<Override PartName="/xl/workbook.xml" ContentType="{kind}sheet.main+xml"/>'
                               f'<Override PartName="/xl/styles.xml" ContentType="{kind}styles+xml"/>'
                               + "".join(f'<Override PartName="/{name}" ContentType="{kind}worksheet+xml"/>' for name in parts)
                               + "</Types>",
        "_rels/.rels": f'<Relationships {RELS}><Relationship Id="rId1" Type="{REL}officeDocument" Target="xl/workbook.xml"/>'
                       "</Relationships>",
        "xl/workbook.xml": f"<workbook {S} {R}><sheets>{named}</sheets></workbook>",
        "xl/_rels/workbook.xml.rels": f'<Relationships {RELS}>{rels}<Relationship Id="rId99" Type="{REL}styles" '
                                      'Target="styles.xml"/></Relationships>',
        "xl/styles.xml": styles, **parts, **more.get("parts", {})}
    return zipped(members)


def rows(*lines) -> str:
    """Each cell a text, a number, or its own xml."""
    def cell(value, column, row) -> str:
        if value is None:
            return ""
        place = f'{chr(65 + column)}{row}'
        if isinstance(value, tuple):
            value, style = value
            if isinstance(value, str):
                return f'<c r="{place}" s="{style}" t="inlineStr"><is><t>{value}</t></is></c>'
            return f'<c r="{place}" s="{style}"><v>{value}</v></c>'
        if isinstance(value, str):
            return value.replace("@", place) if value.startswith("<") else \
                f'<c r="{place}" t="inlineStr"><is><t>{value}</t></is></c>'
        return f'<c r="{place}"><v>{value}</v></c>'
    return "<sheetData>" + "".join(
        f'<row r="{n}">' + "".join(cell(v, c, n) for c, v in enumerate(line)) + "</row>"
        for n, line in enumerate(lines, 1)) + "</sheetData>"


def shape(text: str, title: bool = False, color: str = "", size: str = "", fill: str = "", off: str = "0") -> str:
    place = '<p:nvPr><p:ph type="title"/></p:nvPr>' if title else "<p:nvPr/>"
    ink = f'<a:solidFill><a:srgbClr val="{color}"/></a:solidFill>' if color else ""
    back = f'<a:solidFill><a:srgbClr val="{fill}"/></a:solidFill>' if fill else ""
    return (f'<p:sp><p:nvSpPr><p:cNvPr id="1" name="x"/><p:cNvSpPr/>{place}</p:nvSpPr><p:spPr><a:xfrm><a:off x="{off}" y="0"/>'
            f'<a:ext cx="1000" cy="1000"/></a:xfrm>{back}</p:spPr><p:txBody><a:bodyPr/>'
            + "".join(f'<a:p><a:r><a:rPr{size and f" sz={chr(34)}{size}{chr(34)}"}>{ink}</a:rPr><a:t>{line}</a:t></a:r></a:p>'
                      for line in text.split("\n")) + "</p:txBody></p:sp>")


def pptx(slides: list) -> bytes:
    """slides: (shapes xml, notes or None, more attributes of the slide)."""
    members = {
        "ppt/presentation.xml": f"<p:presentation {P} {R}><p:sldIdLst>" + "".join(
            f'<p:sldId id="{255 + n}" r:id="rId{n}"/>' for n in range(1, len(slides) + 1))
            + '</p:sldIdLst><p:sldSz cx="9000" cy="5000"/></p:presentation>',
        "ppt/_rels/presentation.xml.rels": f"<Relationships {RELS}>" + "".join(
            f'<Relationship Id="rId{n}" Type="{REL}slide" Target="slides/slide{n}.xml"/>'
            for n in range(1, len(slides) + 1)) + "</Relationships>"}
    for n, (shapes, notes, attributes) in enumerate(slides, 1):
        members[f"ppt/slides/slide{n}.xml"] = f"<p:sld {P} {A} {R} {attributes}><p:cSld><p:spTree>{shapes}</p:spTree></p:cSld></p:sld>"
        if notes:
            members[f"ppt/slides/_rels/slide{n}.xml.rels"] = (
                f'<Relationships {RELS}><Relationship Id="rId1" Type="{REL}notesSlide" Target="../notesSlides/notesSlide{n}.xml"/>'
                "</Relationships>")
            members[f"ppt/notesSlides/notesSlide{n}.xml"] = (
                f'<p:notes {P} {A}><p:cSld><p:spTree><p:sp><p:nvSpPr><p:cNvPr id="2" name="n"/><p:cNvSpPr/><p:nvPr>'
                f'<p:ph type="body"/></p:nvPr></p:nvSpPr><p:spPr/><p:txBody><a:p><a:r><a:t>{notes}</a:t></a:r></a:p></p:txBody>'
                "</p:sp></p:spTree></p:cSld></p:notes>")
    return _office("ppt/presentation.xml",
                   "application/vnd.openxmlformats-officedocument.presentationml.presentation.main+xml", members)


def odf(kind: str, body: str, styles: str = "", **more) -> bytes:
    return zipped({
        "mimetype": f"application/vnd.oasis.opendocument.{kind}",
        "content.xml": f"<office:document-content {ODF}><office:automatic-styles>{styles}</office:automatic-styles>"
                       f"<office:body>{body}</office:body></office:document-content>", **more.get("parts", {})})


def epub(*chapters: str) -> bytes:
    items = "".join(f'<item id="c{n}" href="text/c{n}.xhtml" media-type="application/xhtml+xml"/>' for n in range(len(chapters)))
    spine = "".join(f'<itemref idref="c{n}"/>' for n in range(len(chapters)))
    return zipped({
        "mimetype": "application/epub+zip",
        "META-INF/container.xml": '<container xmlns="urn:oasis:names:tc:opendocument:xmlns:container"><rootfiles>'
                                  '<rootfile full-path="OEBPS/book.opf"/></rootfiles></container>',
        "OEBPS/book.opf": f'<package xmlns="http://www.idpf.org/2007/opf"><manifest>{items}</manifest><spine>{spine}</spine></package>',
        **{f"OEBPS/text/c{n}.xhtml": f"<html><body>{c}</body></html>" for n, c in enumerate(chapters)}})
