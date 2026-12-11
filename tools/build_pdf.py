"""guide.md -> guide.pdf (markdown + pygments + weasyprint, DejaVu shriftlari).

Ishlatish: python tools/build_pdf.py days/<papka>/guide.md
"""
import sys
from pathlib import Path

import markdown
from pygments.formatters import HtmlFormatter
from weasyprint import HTML

CSS = """
@page { size: A4; margin: 2cm; @bottom-center { content: counter(page); font-size: 9pt; color: #666; } }
body { font-family: 'DejaVu Sans', sans-serif; font-size: 10.5pt; line-height: 1.5; color: #222; }
h1 { color: #1a4a7a; font-size: 22pt; border-bottom: 2px solid #1a4a7a; padding-bottom: 4px; }
h2 { color: #1a4a7a; font-size: 15pt; margin-top: 1.4em; page-break-after: avoid; }
h3 { font-size: 12pt; page-break-after: avoid; }
code, pre { font-family: 'DejaVu Sans Mono', monospace; font-size: 8.8pt; }
code { background: #eef1f4; padding: 1px 3px; border-radius: 3px; }
pre, .codehilite { background: #f6f8fa; border: 1px solid #d8dee4; border-radius: 4px; padding: 8px; white-space: pre-wrap; word-wrap: break-word; }
.codehilite pre { border: none; padding: 0; margin: 0; }
table { border-collapse: collapse; margin: 0.8em 0; }
th, td { border: 1px solid #bbb; padding: 4px 8px; }
th { background: #eef1f4; }
.cover { text-align: center; margin-top: 6cm; page-break-after: always; }
img { max-width: 100%; height: auto; }
.cover h1 { border: none; font-size: 28pt; }
"""


def build(md_path):
    md_path = Path(md_path)
    body = markdown.markdown(
        md_path.read_text(encoding="utf-8"),
        extensions=["fenced_code", "codehilite", "tables", "md_in_html"],
        extension_configs={"codehilite": {"guess_lang": False}},
    )
    css = CSS + HtmlFormatter(style="default").get_style_defs(".codehilite")
    html = f"<html><head><meta charset='utf-8'><style>{css}</style></head><body>{body}</body></html>"
    out = md_path.with_suffix(".pdf")
    HTML(string=html, base_url=str(md_path.parent.resolve()) + "/").write_pdf(out)
    print(f"{out} ({out.stat().st_size} bayt)")


if __name__ == "__main__":
    build(sys.argv[1])
