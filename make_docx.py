"""
Convert REPORT.md into a submission-ready Word document.

Produces Module4_Report.docx: Times New Roman 12pt, 1.5 line spacing, embedded
figures with italic captions, formatted tables, hanging-indent references and
footer page numbers.

Run:
    python make_docx.py
"""

import os
import re

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_LINE_SPACING
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor

SRC = "REPORT.md"
OUT = "Module4_Report.docx"

BODY_FONT = "Times New Roman"
BODY_SIZE = Pt(12)
PAGE_WIDTH_IN = 6.5      # US Letter minus 1" margins each side
MAX_FIG_HEIGHT_IN = 3.6  # keeps square plots from filling a whole page


# ---------------------------------------------------------------------------
# document scaffolding
# ---------------------------------------------------------------------------

def setup_styles(doc):
    normal = doc.styles["Normal"]
    normal.font.name = BODY_FONT
    normal.font.size = BODY_SIZE
    normal._element.rPr.rFonts.set(qn("w:eastAsia"), BODY_FONT)
    pf = normal.paragraph_format
    pf.line_spacing_rule = WD_LINE_SPACING.ONE_POINT_FIVE
    pf.space_after = Pt(6)

    for name, size, color, before, after in [
        ("Heading 1", 16, RGBColor(0, 0, 0), 18, 8),
        ("Heading 2", 13, RGBColor(0x1F, 0x38, 0x64), 14, 6),
        ("Heading 3", 12, RGBColor(0x1F, 0x38, 0x64), 10, 4),
    ]:
        st = doc.styles[name]
        st.font.name = BODY_FONT
        st.font.size = Pt(size)
        st.font.bold = True
        st.font.color.rgb = color
        st.paragraph_format.space_before = Pt(before)
        st.paragraph_format.space_after = Pt(after)
        st.paragraph_format.keep_with_next = True


def add_page_numbers(doc):
    """Footer field: 'Page X of Y'."""
    footer = doc.sections[0].footer
    p = footer.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER

    def field(instr):
        r = p.add_run()
        b = OxmlElement("w:fldChar"); b.set(qn("w:fldCharType"), "begin")
        i = OxmlElement("w:instrText"); i.set(qn("xml:space"), "preserve"); i.text = instr
        e = OxmlElement("w:fldChar"); e.set(qn("w:fldCharType"), "end")
        r._r.append(b); r._r.append(i); r._r.append(e)
        r.font.size = Pt(9)

    p.add_run("Page ").font.size = Pt(9)
    field(" PAGE ")
    p.add_run(" of ").font.size = Pt(9)
    field(" NUMPAGES ")


def shade(cell, hex_color):
    el = OxmlElement("w:shd")
    el.set(qn("w:fill"), hex_color)
    cell._tc.get_or_add_tcPr().append(el)


def stretch_table(table, first_col_pct=30):
    """Make the table span the full text width instead of shrinking to content,
    giving the label column extra room so entries stop wrapping."""
    # OOXML enforces child ordering inside tblPr/tcPr - appending tblW at the
    # end silently disables it, so insert it ahead of its schema successors.
    table.autofit = False
    tblPr = table._tbl.tblPr
    for old in tblPr.findall(qn("w:tblW")):
        tblPr.remove(old)
    # Absolute twips rather than percentages: pct widths are correct OOXML but
    # several renderers ignore them, whereas dxa is honoured universally.
    total = int(PAGE_WIDTH_IN * 1440)          # 1440 twips per inch
    w = OxmlElement("w:tblW")
    w.set(qn("w:type"), "dxa")
    w.set(qn("w:w"), str(total))
    tblPr.insert_element_before(
        w, "w:jc", "w:tblCellSpacing", "w:tblInd", "w:tblBorders", "w:shd",
        "w:tblLayout", "w:tblCellMar", "w:tblLook")
    tblPr.get_or_add_tblLayout().type = "fixed"

    n = len(table.columns)
    first = int(total * first_col_pct / 100)
    rest = (total - first) // (n - 1) if n > 1 else total
    widths = [first] + [rest] * (n - 1)

    # tblGrid drives column layout in fixed mode; it must match the cell widths
    grid = table._tbl.find(qn("w:tblGrid"))
    if grid is not None:
        for col, twips in zip(grid.findall(qn("w:gridCol")), widths):
            col.set(qn("w:w"), str(twips))

    for row in table.rows:
        for cell, twips in zip(row.cells, widths):
            tcW = cell._tc.get_or_add_tcPr().get_or_add_tcW()
            tcW.type = "dxa"
            tcW.w = twips


# ---------------------------------------------------------------------------
# inline markdown -> runs
# ---------------------------------------------------------------------------

TOKEN = re.compile(r"(\*\*.+?\*\*|\*[^*]+?\*|`[^`]+?`)", re.S)


def add_runs(paragraph, text, base_italic=False, base_bold=False):
    for part in TOKEN.split(text):
        if not part:
            continue
        bold, italic, mono = base_bold, base_italic, False
        if part.startswith("**") and part.endswith("**") and len(part) > 4:
            part, bold = part[2:-2], True
        elif part.startswith("*") and part.endswith("*") and len(part) > 2:
            part, italic = part[1:-1], True
        elif part.startswith("`") and part.endswith("`"):
            part, mono = part[1:-1], True
        run = paragraph.add_run(part)
        run.bold, run.italic = bold, italic
        if mono:
            run.font.name = "Consolas"
            run.font.size = Pt(11)


# ---------------------------------------------------------------------------
# block builders
# ---------------------------------------------------------------------------

def add_table(doc, rows):
    header, body = rows[0], rows[2:]  # rows[1] is the |---| separator
    table = doc.add_table(rows=1, cols=len(header))
    table.style = "Table Grid"
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = True

    for i, text in enumerate(header):
        cell = table.rows[0].cells[i]
        cell.text = ""
        p = cell.paragraphs[0]
        p.paragraph_format.line_spacing_rule = WD_LINE_SPACING.SINGLE
        p.paragraph_format.space_after = Pt(2)
        add_runs(p, text, base_bold=True)
        shade(cell, "1F3864")
        for r in p.runs:
            r.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)
            r.font.size = Pt(10)

    for n, row in enumerate(body):
        cells = table.add_row().cells
        for i, text in enumerate(row[:len(header)]):
            cells[i].text = ""
            p = cells[i].paragraphs[0]
            p.paragraph_format.line_spacing_rule = WD_LINE_SPACING.SINGLE
            p.paragraph_format.space_after = Pt(2)
            add_runs(p, text)
            for r in p.runs:
                r.font.size = Pt(10)
        if n % 2 == 1:
            for c in cells:
                shade(c, "F2F2F2")

    # widest label column varies by table; 4-col tables have roomier labels
    stretch_table(table, first_col_pct=34 if len(header) <= 4 else 26)
    doc.add_paragraph().paragraph_format.space_after = Pt(4)


def png_size(path):
    """Pixel dimensions straight from the PNG IHDR chunk - no PIL dependency."""
    with open(path, "rb") as fh:
        head = fh.read(24)
    return int.from_bytes(head[16:20], "big"), int.from_bytes(head[20:24], "big")


def add_figure(doc, path):
    """Scale to the page width, but cap height so tall figures do not eat a
    whole page - a square plot at full width would run to ~6 inches."""
    if not os.path.exists(path):
        print(f"  ! missing figure: {path}")
        return None
    px_w, px_h = png_size(path)
    width = PAGE_WIDTH_IN
    if px_w / px_h < 1.9:                       # not a wide panel
        width = min(width, MAX_FIG_HEIGHT_IN * px_w / px_h)
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(8)
    p.paragraph_format.space_after = Pt(2)
    p.paragraph_format.keep_with_next = True
    p.add_run().add_picture(path, width=Inches(width))
    return width, width * px_h / px_w


def add_caption(doc, text):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.line_spacing_rule = WD_LINE_SPACING.SINGLE
    p.paragraph_format.space_after = Pt(12)
    add_runs(p, text, base_italic=True)
    for r in p.runs:
        r.font.size = Pt(10)


def add_reference(doc, text):
    p = doc.add_paragraph()
    pf = p.paragraph_format
    pf.left_indent = Inches(0.5)
    pf.first_line_indent = Inches(-0.5)   # hanging indent
    pf.space_after = Pt(10)
    pf.line_spacing_rule = WD_LINE_SPACING.ONE_POINT_FIVE
    add_runs(p, text)


# ---------------------------------------------------------------------------
# main conversion
# ---------------------------------------------------------------------------

def convert():
    lines = open(SRC, encoding="utf-8").read().split("\n")
    doc = Document()
    setup_styles(doc)
    add_page_numbers(doc)

    in_refs = False
    i = 0
    n_fig = n_tab = n_ref = 0

    while i < len(lines):
        line = lines[i].rstrip()
        stripped = line.strip()

        # --- skip rules, blanks, and the draft blockquote
        if not stripped or stripped == "---" or stripped.startswith(">"):
            i += 1
            continue

        # --- figure caption: ***Figure N.** ... *
        if stripped.startswith("***Figure"):
            add_caption(doc, stripped[1:-1] if stripped.endswith("*") else stripped[1:])
            i += 1
            continue

        # --- image
        m = re.match(r"!\[.*?\]\((.+?)\)", stripped)
        if m:
            add_figure(doc, m.group(1))
            n_fig += 1
            i += 1
            continue

        # --- table
        if stripped.startswith("|"):
            rows = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                cells = [c.strip() for c in lines[i].strip().strip("|").split("|")]
                rows.append(cells)
                i += 1
            if len(rows) >= 2:
                add_table(doc, rows)
                n_tab += 1
            continue

        # --- headings
        if stripped.startswith("#"):
            level = len(stripped) - len(stripped.lstrip("#"))
            text = stripped[level:].strip()
            in_refs = text.lower().startswith("references")
            if level == 1:
                p = doc.add_paragraph()
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                p.paragraph_format.space_after = Pt(4)
                r = p.add_run(text)
                r.bold, r.font.size = True, Pt(18)
            else:
                doc.add_heading(text, level=min(level - 1, 3) if level > 1 else 1)
            i += 1
            continue

        # --- bullet
        if stripped.startswith("- "):
            p = doc.add_paragraph(style="List Bullet")
            pf = p.paragraph_format
            pf.space_after = Pt(4)
            pf.line_spacing_rule = WD_LINE_SPACING.ONE_POINT_FIVE
            pf.left_indent = Inches(0.35)       # wrapped lines clear the bullet
            pf.first_line_indent = Inches(-0.2)
            add_runs(p, stripped[2:])
            i += 1
            continue

        # --- paragraph (gather until blank)
        buf = [stripped]
        i += 1
        while i < len(lines) and lines[i].strip() and not re.match(
                r"^(#|\||!\[|- |\*\*\*Figure|---|>)", lines[i].strip()):
            buf.append(lines[i].strip())
            i += 1
        text = " ".join(buf)

        if in_refs:
            add_reference(doc, text)
            n_ref += 1
        else:
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
            add_runs(p, text)

    doc.save(OUT)
    print(f"Wrote {OUT}")
    print(f"  figures embedded : {n_fig}")
    print(f"  tables formatted : {n_tab}")
    print(f"  references       : {n_ref}")


if __name__ == "__main__":
    convert()
