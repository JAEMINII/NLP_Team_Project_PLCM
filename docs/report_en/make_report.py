"""Build docs/report_en/PLCM_report_en.docx: two-column paper layout (Times New Roman + 바탕), stdlib only.
Usage: python make_report.py
Text lives in report_content.py (English version of the team's Korean report). Figures come from docs/figures.
"""
import os, re, zipfile
from xml.sax.saxutils import escape

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "PLCM_report_en.docx")

from report_content import C  # the report text (English)

# ------------------------------------------------------------------ docx writer
FONT_L, FONT_K = "Times New Roman", "바탕"


def rpr(size=20, bold=False, italic=False):
    return (f'<w:rPr><w:rFonts w:ascii="{FONT_L}" w:hAnsi="{FONT_L}" w:eastAsia="{FONT_K}" w:cs="{FONT_L}"/>'
            + ("<w:b/>" if bold else "") + ("<w:i/>" if italic else "") + f'<w:sz w:val="{size}"/><w:szCs w:val="{size}"/></w:rPr>')


FOOTNOTES = []    # footnote texts; [[fn:...]] in body text becomes a Word footnote


def _runs(text, size, bold, italic):
    out = []
    for i, part in enumerate(re.split(r"\*\*(.+?)\*\*", text)):
        if part:
            out.append(f'<w:r>{rpr(size, bold or i % 2 == 1, italic)}<w:t xml:space="preserve">{escape(part)}</w:t></w:r>')
    return "".join(out)


def runs(text, size=20, bold=False, italic=False):
    out = []
    for i, part in enumerate(re.split(r"\[\[fn:(.+?)\]\]", text)):
        if i % 2 == 0:
            out.append(_runs(part, size, bold, italic))
        else:
            FOOTNOTES.append(part); k = len(FOOTNOTES)
            out.append(f'<w:r><w:rPr><w:vertAlign w:val="superscript"/><w:sz w:val="{size}"/></w:rPr><w:footnoteReference w:id="{k}"/></w:r>')
    return "".join(out)


def para(text, size=20, bold=False, italic=False, align="both", before=0, after=60, indent=0, keep=False, hanging=0):
    ind = f'<w:ind w:firstLine="{indent}"/>' if indent else (f'<w:ind w:left="{hanging}" w:hanging="{hanging}"/>' if hanging else "")
    return (f'<w:p><w:pPr>{"<w:keepNext/>" if keep else ""}<w:wordWrap w:val="0"/><w:spacing w:before="{before}" w:after="{after}" w:line="264" w:lineRule="auto"/>'
            f'{ind}<w:jc w:val="{align}"/></w:pPr>{runs(text, size, bold, italic)}</w:p>')


FIG_DIR = os.path.join(HERE, "..", "figures")
MEDIA = []        # (zip name, source path)


def figure(name, width_frac=1.0):
    """Inline PNG from docs/figures, width = width_frac x the full text width (both columns)."""
    import struct
    path = os.path.join(FIG_DIR, name + ".png")
    w_px, h_px = struct.unpack(">II", open(path, "rb").read(24)[16:24])
    MEDIA.append((f"media/image{len(MEDIA) + 1}.png", path)); k = len(MEDIA)
    cx = int(9752 * 635 * width_frac); cy = int(cx * h_px / w_px)      # 9752 twips of text width, 635 EMU per twip
    return (f'<w:p><w:pPr><w:keepNext/><w:spacing w:before="120" w:after="40"/><w:jc w:val="center"/></w:pPr><w:r><w:drawing>'
            f'<wp:inline distT="0" distB="0" distL="0" distR="0"><wp:extent cx="{cx}" cy="{cy}"/><wp:docPr id="{k}" name="Figure {k}"/>'
            '<a:graphic xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main">'
            '<a:graphicData uri="http://schemas.openxmlformats.org/drawingml/2006/picture">'
            '<pic:pic xmlns:pic="http://schemas.openxmlformats.org/drawingml/2006/picture">'
            f'<pic:nvPicPr><pic:cNvPr id="{k}" name="{name}.png"/><pic:cNvPicPr/></pic:nvPicPr>'
            f'<pic:blipFill><a:blip r:embed="rIdImg{k}"/><a:stretch><a:fillRect/></a:stretch></pic:blipFill>'
            f'<pic:spPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="{cx}" cy="{cy}"/></a:xfrm><a:prstGeom prst="rect"><a:avLst/></a:prstGeom></pic:spPr>'
            '</pic:pic></a:graphicData></a:graphic></wp:inline></w:drawing></w:r></w:p>')


def table(widths, rows):
    total = sum(widths); scale = 4560 / total            # column width of the two-column layout (twips)
    w = [int(x * scale) for x in widths]
    border = '<w:{0} w:val="single" w:sz="{1}" w:space="0" w:color="000000"/>'
    out = [f'<w:tbl><w:tblPr><w:tblW w:w="{sum(w)}" w:type="dxa"/><w:jc w:val="center"/><w:tblLayout w:type="fixed"/>'
           '<w:tblCellMar><w:left w:w="50" w:type="dxa"/><w:right w:w="50" w:type="dxa"/></w:tblCellMar></w:tblPr><w:tblGrid>'
           + "".join(f'<w:gridCol w:w="{x}"/>' for x in w) + "</w:tblGrid>"]
    for i, row in enumerate(rows):
        b = []
        if i == 0:
            b += [border.format("top", 8), border.format("bottom", 4)]
        if i == len(rows) - 1:
            b.append(border.format("bottom", 8))
        out.append("<w:tr><w:trPr><w:cantSplit/>" + ("<w:tblHeader/>" if i == 0 else "") + "</w:trPr>")
        for j, cell in enumerate(row):
            al = "left" if j == 0 or len(cell) > 12 else "center"
            out.append(f'<w:tc><w:tcPr><w:tcW w:w="{w[j]}" w:type="dxa"/><w:tcBorders>{"".join(b)}</w:tcBorders></w:tcPr>'
                       f'{para(cell, 16, bold=(i == 0), align=al, after=0, keep=(i < len(rows) - 1))}</w:tc>')
        out.append("</w:tr>")
    out.append("</w:tbl>")
    return "".join(out) + para("", 8, after=60)


def sect(cols, last=False):
    s = ('<w:sectPr><w:type w:val="continuous"/><w:pgSz w:w="11906" w:h="16838"/>'
         '<w:pgMar w:top="1134" w:right="1077" w:bottom="1134" w:left="1077" w:header="567" w:footer="567" w:gutter="0"/>'
         f'<w:cols w:num="{cols}" w:space="340"/>'
         '<w:pgNumType w:start="1"/></w:sectPr>')
    return s if last else f'<w:p><w:pPr>{s}</w:pPr></w:p>'


body = []
for kind, *a in C:
    if kind == "title":
        body.append(para(a[0], 32, bold=True, align="center", before=120, after=160))
    elif kind == "meta":
        body.append(para(a[0], 20, align="center", after=40))
    elif kind == "abs":
        body.append(para(a[0], 19, align="both", before=200, after=200))
    elif kind == "cols":
        body.append(sect(1))
    elif kind == "h1":
        body.append(para(a[0], 22, bold=True, align="left", before=200, after=80, keep=True))
    elif kind == "h2":
        body.append(para(a[0], 20, bold=True, align="left", before=120, after=40, keep=True))
    elif kind == "p":
        body.append(para(a[0], 20, indent=200))
    elif kind == "eq":
        body.append(para(a[0], 18, italic=True, align="center", before=40, after=80))
    elif kind == "cap":
        body.append(para(a[0], 17, bold=True, align="center", before=80, after=40, keep=True))
    elif kind == "table":
        body.append(table(*a))
    elif kind == "fig":            # (png name in docs/figures, caption, width as a share of the full text width)
        name, cap, frac = a
        cap_p = para(cap, 17, align="center" if frac > 0.5 else "both", before=20, after=160)
        if frac > 0.5:             # spans both columns: close the two-column section, figure in a one-column one
            body += [sect(2), figure(name, frac), cap_p, sect(1)]
        else:
            body += [figure(name, frac), cap_p]
    elif kind == "ref":
        body.append(para(a[0], 16, align="left", after=40, hanging=284))
body.append(sect(2, last=True))

NS = ('xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main" '
      'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" '
      'xmlns:wp="http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing"')
document = f'<?xml version="1.0" encoding="UTF-8" standalone="yes"?><w:document {NS}><w:body>{"".join(body)}</w:body></w:document>'
styles = (f'<?xml version="1.0" encoding="UTF-8" standalone="yes"?><w:styles {NS}><w:docDefaults><w:rPrDefault>{rpr(19)}</w:rPrDefault>'
          '<w:pPrDefault><w:pPr><w:spacing w:after="60"/></w:pPr></w:pPrDefault></w:docDefaults>'
          '<w:style w:type="paragraph" w:default="1" w:styleId="Normal"><w:name w:val="Normal"/></w:style></w:styles>')
fn_xml = "".join(f'<w:footnote w:id="{k}"><w:p><w:pPr><w:spacing w:after="0"/><w:jc w:val="both"/></w:pPr>'
                 f'<w:r><w:rPr><w:vertAlign w:val="superscript"/><w:sz w:val="16"/></w:rPr><w:footnoteRef/></w:r>'
                 f'{_runs(" " + t, 16, False, False)}</w:p></w:footnote>' for k, t in enumerate(FOOTNOTES, 1))
footnotes = (f'<?xml version="1.0" encoding="UTF-8" standalone="yes"?><w:footnotes {NS}>'
             '<w:footnote w:type="separator" w:id="-1"><w:p><w:r><w:separator/></w:r></w:p></w:footnote>'
             '<w:footnote w:type="continuationSeparator" w:id="0"><w:p><w:r><w:continuationSeparator/></w:r></w:p></w:footnote>'
             + fn_xml + '</w:footnotes>')
ctypes = ('<?xml version="1.0" encoding="UTF-8" standalone="yes"?><Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
          '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
          '<Default Extension="xml" ContentType="application/xml"/><Default Extension="png" ContentType="image/png"/>'
          '<Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/>'
          '<Override PartName="/word/styles.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.styles+xml"/>'
          '<Override PartName="/word/footnotes.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.footnotes+xml"/></Types>')
rels = ('<?xml version="1.0" encoding="UTF-8" standalone="yes"?><Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="word/document.xml"/></Relationships>')
doc_rels = ('<?xml version="1.0" encoding="UTF-8" standalone="yes"?><Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/styles" Target="styles.xml"/>'
            '<Relationship Id="rIdFn" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/footnotes" Target="footnotes.xml"/>'
            + "".join(f'<Relationship Id="rIdImg{k}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/image" '
                      f'Target="{zn}"/>' for k, (zn, _) in enumerate(MEDIA, 1)) + '</Relationships>')
with zipfile.ZipFile(OUT, "w", zipfile.ZIP_DEFLATED) as z:
    z.writestr("[Content_Types].xml", ctypes); z.writestr("_rels/.rels", rels)
    z.writestr("word/document.xml", document); z.writestr("word/styles.xml", styles); z.writestr("word/footnotes.xml", footnotes); z.writestr("word/_rels/document.xml.rels", doc_rels)
    for zn, src in MEDIA:
        z.write(src, "word/" + zn)
print("wrote", OUT)
