"""Typeset the review article locally. Requires ReportLab and Matplotlib."""
import argparse
import io
import re
import subprocess
import sys
from pathlib import Path
from xml.sax.saxutils import escape

from matplotlib import get_data_path
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas
from reportlab.platypus import Image, Paragraph, Table, TableStyle

ROOT = Path(__file__).resolve().parents[1]
PAPER = ROOT / "docs" / "manuscript"
WIDTH, HEIGHT = A4
LEFT = 47
BODY = WIDTH - 2 * LEFT
INK = "#162F44"
TEAL = "#006962"
SECTIONS = (
    "Overview", "Cohort flow", "Methods", "Primary endpoints",
    "EEG error analysis", "ECG error analysis", "Discussion", "Transparency",
)
# These are column fractions in article order, independent of the data.
COLUMNS = ((.20, .11, .09, .40, .20), (.22, .16, .31, .31),
           (.25, .20, .17, .21, .17), (.19, .145, .115, .12, .105, .135, .19))


def inline(text):
    """Preserve web citations and avoid embedding workstation file locations."""
    def link(m):
        label, url = m.groups()
        if url.startswith("https://"):
            return f'<a color="{TEAL}" href="{url}"><u>{label}</u></a>'
        return label

    clean = re.sub(r"\[([^\]]+)\]\(([^)]+)\)", link, escape(text))
    return re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", clean)


def paragraph(text, font, size, leading, color=INK):
    return Paragraph(inline(text), ParagraphStyle("paper", fontName=font, fontSize=size,
                                                  leading=leading, textColor=colors.HexColor(color)))


def tabulate(block, number):
    rows = [line.strip("|").split("|") for line in block.splitlines()]
    del rows[1]
    widths = [v * BODY for v in COLUMNS[number]]
    if any(len(row) != len(widths) for row in rows):
        raise ValueError("Table shape changed. Review the print layout.")
    values = [[cell.strip() for cell in row] for row in rows]
    for i, row in enumerate(values):
        for value, width in zip(row, widths):
            if pdfmetrics.stringWidth(value, "SansBold" if not i else "Sans", 8.5) > width - 10:
                raise ValueError(f"Table cell too wide: {value}")
    table = Table(values, colWidths=widths, rowHeights=21)
    table.setStyle(TableStyle([
        ("FONTNAME", (0, 0), (-1, -1), "Sans"),
        ("FONTSIZE", (0, 0), (-1, -1), 8.5),
        ("TEXTCOLOR", (0, 1), (-1, -1), colors.HexColor(INK)),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.HexColor("#EDF4F5"), colors.white]),
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor(INK)),
        ("FONTNAME", (0, 0), (-1, 0), "SansBold"),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("ALIGN", (1, 0), (-1, -1), "RIGHT"),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("LINEBELOW", (0, -1), (-1, -1), .6, colors.HexColor(TEAL)),
    ]))
    return table


def blocks(source, scale):
    pages, number = [[]], 0
    for block in source.split("\n\n"):
        if block.startswith("<!--"):
            continue
        if block.startswith("## ") and block not in ("## Introduction", "## Abstract"):
            pages.append([])
        body = pages[-1]
        if block.startswith("# "):
            body.append((paragraph(block[2:], "SansBold", 23, 28), 10))
        elif block.startswith("## ") and len(pages[-1]) == 0:
            body.append((paragraph(block[3:], "SansBold", 19, 24), 12))
        elif block.startswith("##"):
            body.append((paragraph(block.lstrip("# "), "SansBold", 12, 16, TEAL), 4))
        elif block.startswith("**Research manuscript"):
            body.append((paragraph("Retrospective pilot  /  Research manuscript", "Sans", 11, 16, TEAL), 18))
        elif block.startswith("|"):
            body.append((tabulate(block, number), 12))
            number += 1
        elif block.startswith("!["):
            path = (PAPER / block.split("](")[1].rstrip(")")).resolve()
            if path not in (PAPER / "eeg_scores.png", PAPER.parent / "incart_recall.png"):
                raise ValueError("Unexpected figure")
            image = Image(str(path))
            image.drawHeight = BODY * image.imageHeight / image.imageWidth
            image.drawWidth = BODY
            body.append((image, 4))
        elif block.startswith(("**Figure ", "**Table ")):
            body.append((paragraph(block, "Sans", 9.2, 12.6), 7))
        elif block.startswith("1. "):
            for line in block.splitlines():
                body.append((paragraph(line, "Sans", 9.1, 12.8), 6))
        else:
            body.append((paragraph(block, "Serif", 10.35 * scale, 14.5 * scale), 10))
    if len(pages) != len(SECTIONS) or number != len(COLUMNS):
        raise ValueError("Review pagination after changing article sections")
    return pages


def render():
    fonts = Path(get_data_path()) / "fonts" / "ttf"
    for family, face in [("Sans", "DejaVuSans"), ("Serif", "DejaVuSerif")]:
        for suffix, style in [("", ""), ("Bold", "-Bold")]:
            pdfmetrics.registerFont(TTFont(family + suffix, str(fonts / (face + style + ".ttf"))))
        pdfmetrics.registerFontFamily(family, normal=family, bold=family + "Bold")

    source = (PAPER / "ARTICLE.md").read_text(encoding="utf-8").strip()
    out = io.BytesIO()
    canvas = Canvas(out, pagesize=A4, pageCompression=True)
    canvas.setTitle(source.splitlines()[0][2:])
    canvas.setAuthor("")
    canvas.setCreator("biomed-ml manuscript renderer")
    canvas.setSubject("Retrospective external validation pilot. Draft for review.")
    for scale in (1, .98, .96, .94, .92):
        pages = blocks(source, scale)
        heights = [sum(item.wrap(BODY, HEIGHT)[1] + gap for item, gap in body) for body in pages]
        if max(heights) <= HEIGHT - 113:
            break
    else:
        raise ValueError(f"Page overflow in points: {heights}")

    for n, (page, label) in enumerate(zip(pages, SECTIONS, strict=True), 1):
        canvas.bookmarkPage(str(n))
        canvas.addOutlineEntry(label, str(n))
        canvas.setFillColor(colors.HexColor(TEAL))
        canvas.setFont("SansBold", 9)
        canvas.drawString(LEFT, HEIGHT - 32, "BIOMED-ML    /    RESEARCH")
        canvas.drawRightString(WIDTH - LEFT, HEIGHT - 32, label.upper())
        canvas.setStrokeColor(colors.HexColor("#A1C1C1"))
        canvas.line(LEFT, HEIGHT - 42, WIDTH - LEFT, HEIGHT - 42)
        canvas.line(LEFT, 43, WIDTH - LEFT, 43)
        canvas.setFont("Sans", 8.5)
        canvas.drawString(LEFT, 26, "Draft for review    /    Cross-site EEG and ECG evaluation")
        canvas.drawRightString(WIDTH - LEFT, 26, f"{n:02}    /    {len(SECTIONS):02}")
        y = HEIGHT - 60
        for item, gap in page:
            y -= item.wrap(BODY, HEIGHT)[1]
            item.drawOn(canvas, LEFT, y)
            y -= gap
        canvas.showPage()
    canvas.save()
    return out.getvalue()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    path = parser.parse_args().destination
    if path.suffix.lower() != ".pdf":
        parser.error("Choose a new PDF path")
    subprocess.run([sys.executable, str(ROOT / "scripts/build_manuscript.py"), "--check"], check=True)
    content = render()
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as stream:
        stream.write(content)
    print(f"Rendered {len(SECTIONS)} pages.")
