"""Builds a Word file with every result table and figure:  python reports/generate_report_docx.py

This is the results appendix. The written IEEE report is CS370_OEL_Report_IEEE_Updated.docx.
"""

from __future__ import annotations

from pathlib import Path
import sys

from docx import Document
from docx.shared import Inches, Pt

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.settings import REPORTS_DIR, stamp
from experiments.tables import build_tables


def build_results_docx() -> Path:
    doc = Document()
    doc.styles["Normal"].font.name = "Times New Roman"
    doc.styles["Normal"].font.size = Pt(10)
    doc.add_heading("CS-370 OEL: result tables and figures", level=0)
    doc.add_paragraph(stamp())

    for number, (title, header, rows) in enumerate(build_tables(), start=1):
        doc.add_heading(f"Table {number}. {title}", level=2)
        table = doc.add_table(rows=1, cols=len(header))
        table.style = "Table Grid"
        for line in (header, *rows):
            cells = table.rows[0].cells if line is header else table.add_row().cells
            for cell, value in zip(cells, line):
                run = cell.paragraphs[0].add_run(str(value))
                run.font.size = Pt(8)
                run.bold = line is header
        doc.add_paragraph(stamp()).runs[0].font.size = Pt(8)

    for number, image in enumerate(sorted(REPORTS_DIR.glob("p*.png")), start=1):
        doc.add_picture(str(image), width=Inches(5.8))
        doc.add_paragraph(f"Figure {number}. {image.stem}. {stamp()}").runs[0].font.size = Pt(8)

    out = REPORTS_DIR / "CS370_OEL_Results_Appendix.docx"
    doc.save(out)
    return out


if __name__ == "__main__":
    print(build_results_docx())
