#!/usr/bin/env python
"""Render a phase results Markdown file to HTML and PDF.

Replaces the original Windows pipeline (pandoc -> Chrome --print-to-pdf), which
needed two binaries absent from the Linux box, with python-markdown + WeasyPrint.
The stylesheet is `Phase 3/_report.css` verbatim, so the output matches the
original layout conventions: A4, Segoe UI 10.5pt, bordered 8.8pt tables.

This script RENDERS; it never recomputes a number. The Markdown is the source of
truth and is not modified.

    python tools/render_report_pdf.py "Phase 2/PHASE2_RESULTS.md"
"""
from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import markdown  # type: ignore
from weasyprint import CSS, HTML  # type: ignore

ROOT = Path(__file__).resolve().parent.parent
CSS_PATH = ROOT / "Phase 3" / "_report.css"
EXTENSIONS = ["tables", "fenced_code", "attr_list", "md_in_html", "sane_lists"]


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def render(md_path: Path) -> tuple[Path, Path]:
    if not md_path.exists():
        raise SystemExit(f"REFUSED: {md_path} does not exist.")
    if not CSS_PATH.exists():
        raise SystemExit(f"REFUSED: stylesheet missing at {CSS_PATH}.")

    body = markdown.markdown(md_path.read_text(encoding="utf-8"), extensions=EXTENSIONS)
    doc = (
        "<!doctype html>\n<html lang=\"en\"><head><meta charset=\"utf-8\">\n"
        f"<title>{md_path.stem}</title>\n"
        f"<link rel=\"stylesheet\" href=\"{CSS_PATH.name}\">\n"
        "</head><body>\n" + body + "\n</body></html>\n"
    )

    html_path = md_path.with_suffix(".html")
    pdf_path = md_path.with_suffix(".pdf")
    html_path.write_text(doc, encoding="utf-8")

    # base_url = the Markdown's own directory, so relative <img> paths resolve
    # exactly as they do for the Markdown reader.
    HTML(string=doc, base_url=str(md_path.parent)).write_pdf(
        pdf_path, stylesheets=[CSS(filename=str(CSS_PATH))]
    )
    return html_path, pdf_path


def main() -> int:
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    for arg in sys.argv[1:]:
        md = Path(arg)
        if not md.is_absolute():
            md = ROOT / md
        html_path, pdf_path = render(md)
        print(f"source  {md.relative_to(ROOT)}")
        print(f"        {md.stat().st_size:>9,} B  sha256 {sha256(md)[:16]}")
        for out in (html_path, pdf_path):
            print(f"wrote   {out.relative_to(ROOT)}")
            print(f"        {out.stat().st_size:>9,} B  sha256 {sha256(out)[:16]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
