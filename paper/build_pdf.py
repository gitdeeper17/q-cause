#!/usr/bin/env python3
"""
Q-CAUSE / EXP-01 — PDF build script (WeasyPrint)
"""

import sys
from pathlib import Path

import markdown
from weasyprint import HTML, CSS

HERE = Path(__file__).parent
MD_FILES = [
    "00_abstract.md",
    "01_introduction.md",
    "02_methodology.md",
    "03_results.md",
    "04_discussion.md",
    "05_conclusion.md",
    "06_back_matter.md",
]
OUTPUT_HTML = HERE / "Q-CAUSE_EXP-01.html"
OUTPUT_PDF = HERE / "Q-CAUSE_EXP-01.pdf"
STYLE_CSS = HERE / "style.css"

md_extensions = [
    "extra", "toc", "sane_lists", "smarty",
    "codehilite", "tables", "fenced_code",
    "footnotes", "attr_list", "def_list",
]

md = markdown.Markdown(extensions=md_extensions)

parts = []
for fname in MD_FILES:
    fp = HERE / fname
    if not fp.exists():
        print(f"⚠️  Missing: {fname}")
        continue
    print(f"📖 Reading {fname} ({fp.stat().st_size:,} bytes)")
    parts.append(fp.read_text(encoding="utf-8"))

combined_md = "\n\n".join(parts)
html_body = md.convert(combined_md)
print(f"✅ Markdown → HTML: {len(html_body):,} chars")

html_doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Q-CAUSE — EXP-01</title>
<link rel="stylesheet" href="style.css">
</head>
<body>
{html_body}
</body>
</html>
"""

OUTPUT_HTML.write_text(html_doc, encoding="utf-8")
print(f"✅ HTML written: {OUTPUT_HTML.name} ({OUTPUT_HTML.stat().st_size:,} bytes)")

print("🔨 Rendering PDF (this may take 10–30 seconds)...")

try:
    # Render once, get both pages count and PDF
    rendered = HTML(filename=str(OUTPUT_HTML), base_url=str(HERE)).render(
        stylesheets=[CSS(filename=str(STYLE_CSS))]
    )
    n_pages = len(rendered.pages)
    rendered.write_pdf(str(OUTPUT_PDF))

    size_kb = OUTPUT_PDF.stat().st_size / 1024
    print(f"✅ PDF written: {OUTPUT_PDF.name} ({size_kb:.1f} KB)")
    print(f"📄 Pages: {n_pages}")

except Exception as e:
    print(f"❌ PDF rendering failed: {e}")
    sys.exit(1)

print("\n" + "═" * 60)
print("Q-CAUSE / EXP-01 — Build Summary")
print("═" * 60)
print(f"  Markdown files:  {len(MD_FILES)}")
print(f"  HTML file:       {OUTPUT_HTML.name}")
print(f"  PDF file:        {OUTPUT_PDF.name}")
print(f"  PDF size:        {OUTPUT_PDF.stat().st_size / 1024:.1f} KB")
print(f"  PDF pages:       {n_pages}")
print("═" * 60)
