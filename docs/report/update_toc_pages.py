"""Reads page numbers from the rendered report PDF into toc_pages.json (used by build_report.py).

  python docs/report/update_toc_pages.py docs/report/VIGIL_Capstone_Report.pdf
Rebuild the report afterwards so the contents tables show the numbers.
"""
import json
import re
import sys
from pathlib import Path

import pypdfium2 as pdfium

pdf = pdfium.PdfDocument(sys.argv[1])
pages = {}
started = False
for i in range(len(pdf)):
    text = pdf[i].get_textpage().get_text_range().replace("\r", "")
    m = re.search(r"^.*\bPage\s+(\d+)\s*$", text, re.M)  # footer line
    if not m:
        continue  # front matter has no "Page N" footer
    n = int(m.group(1))
    lines = [ln.strip() for ln in text.split("\n")]
    for ln in lines:
        c = re.fullmatch(r"CHAPTER (\d+)", ln)
        if c:
            started = True
            pages.setdefault(f"ch:{c.group(1)}", n)
        if ln == "REFERENCES":
            pages.setdefault("un:R", n)
        for k in ("A", "B"):
            if ln.startswith(f"APPENDIX {k}"):
                pages.setdefault(f"un:{k}", n)
    for kind, word in (("fig", "Figure"), ("tab", "Table")):
        for num in re.findall(rf"{word} ([0-9A-Z]+\.\d+):", text):
            pages.setdefault(f"{kind}:{num}", n)
out = Path(__file__).resolve().parent / "toc_pages.json"
out.write_text(json.dumps(pages, indent=1, sort_keys=True))
print(len(pages), "entries ->", out)
