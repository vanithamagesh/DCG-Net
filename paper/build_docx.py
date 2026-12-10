import subprocess
import sys
from pathlib import Path

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Mm, Pt, RGBColor

HERE = Path(__file__).resolve().parent
SRC = HERE / "PulseVessel_manuscript.md"
OUT = HERE / "PulseVessel_manuscript.docx"


def set_font(style, size, bold=None, italic=None):
    style.font.name = "Times New Roman"; style.font.size = Pt(size); style.font.color.rgb = RGBColor(0, 0, 0)
    rpr = style.element.get_or_add_rPr(); fonts = rpr.find(qn("w:rFonts"))
    if fonts is None:
        fonts = OxmlElement("w:rFonts"); rpr.append(fonts)
    for k in ("w:ascii", "w:hAnsi", "w:eastAsia", "w:cs"):
        fonts.set(qn(k), "Times New Roman")
    for k in ("w:asciiTheme", "w:hAnsiTheme", "w:eastAsiaTheme", "w:cstheme"):
        if fonts.get(qn(k)) is not None:
            del fonts.attrib[qn(k)]
    if bold is not None:
        style.font.bold = bold
    if italic is not None:
        style.font.italic = italic


def borders(table):
    pr = table._tbl.tblPr; b = OxmlElement("w:tblBorders")
    for old in pr.findall(qn("w:tblBorders")):
        pr.remove(old)
    for edge, size in (("top", 8), ("bottom", 8), ("insideH", 4)):
        e = OxmlElement(f"w:{edge}"); e.set(qn("w:val"), "single"); e.set(qn("w:sz"), str(size)); e.set(qn("w:space"), "0"); e.set(qn("w:color"), "000000"); b.append(e)
    later = [c for c in pr if c.tag in {qn(f"w:{k}") for k in ("shd", "tblLayout", "tblCellMar", "tblLook", "tblCaption", "tblDescription")}]
    if later:
        later[0].addprevious(b)
    else:
        pr.append(b)


def clean_math(doc):
    m = "{http://schemas.openxmlformats.org/officeDocument/2006/math}"
    for rpr in doc.element.body.iter(m + "rPr"):
        if rpr.find(m + "nor") is not None:
            for k in ("scr", "sty"):
                for e in rpr.findall(m + k):
                    rpr.remove(e)
        for k in ("scr", "sty"):
            for e in rpr.findall(m + k)[1:]:
                rpr.remove(e)


def main():
    import pypandoc
    subprocess.check_call([pypandoc.get_pandoc_path(), str(SRC), "-f", "markdown+tex_math_dollars+pipe_tables+implicit_figures+link_attributes", "-o", str(OUT), "--resource-path", str(HERE)], cwd=HERE)
    doc = Document(OUT)
    for s in doc.sections:
        s.page_width, s.page_height = Mm(210), Mm(297)
        s.left_margin = s.right_margin = s.top_margin = s.bottom_margin = Mm(25)
        s.header_distance = s.footer_distance = Mm(12.5); s.gutter = Mm(0)
    sizes = {"Normal": 11, "Body Text": 11, "First Paragraph": 11, "Compact": 10, "Title": 16, "Heading 1": 13, "Heading 2": 11.5,
             "Image Caption": 9.5, "Table Caption": 9.5, "Captioned Figure": 11, "Figure": 11}
    for st in doc.styles:
        if st.name in sizes:
            set_font(st, sizes[st.name], bold=True if st.name.startswith(("Heading", "Title")) else None, italic=False if st.name in ("Image Caption", "Table Caption") else None)
            pf = st.paragraph_format
            if st.name in ("Body Text", "First Paragraph"):
                pf.space_after = Pt(6); pf.space_before = Pt(0); pf.line_spacing = 1.1; pf.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
            if st.name.startswith("Heading"):
                pf.space_before = Pt(12); pf.space_after = Pt(5); pf.keep_with_next = True
            if st.name in ("Image Caption", "Table Caption"):
                pf.space_after = Pt(10); pf.space_before = Pt(4)
            if st.name == "Table Caption":
                pf.keep_with_next = True
    for t in doc.tables:
        t.alignment = WD_TABLE_ALIGNMENT.CENTER; borders(t)
        nxt = t._tbl.getnext()
        if nxt is not None and nxt.tag == qn("w:p"):
            ppr = nxt.get_or_add_pPr(); sp = ppr.find(qn("w:spacing"))
            if sp is None:
                sp = OxmlElement("w:spacing"); ppr.append(sp)
            sp.set(qn("w:before"), "200")
        for i, row in enumerate(t.rows):
            for cell in row.cells:
                for p in cell.paragraphs:
                    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
                    for r in p.runs:
                        r.font.size = Pt(9.5); r.font.name = "Times New Roman"; r.font.bold = True if i == 0 else None
    for p in doc.paragraphs:
        if p._p.findall(".//" + qn("w:drawing")):
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER; p.paragraph_format.keep_with_next = True
    clean_math(doc)
    doc.save(OUT)
    print(OUT)


if __name__ == "__main__":
    main()
