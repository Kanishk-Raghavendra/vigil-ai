#!/bin/zsh
# Builds the paper .docx and exports a PDF with Microsoft Word (macOS).  zsh docs/paper/render_paper.sh [img-dir]
setopt null_glob
ROOT=${0:A:h:h:h}; D=$ROOT/docs/paper; N=VIGIL_IEEE_draft; PY=$ROOT/.venv/bin/python
# close only this paper if Word already has it open; other documents are left alone
osascript -e "tell application \"Microsoft Word\" to if (exists document \"$N.docx\") then close document \"$N.docx\" saving no" >/dev/null 2>&1
sleep 2; rm -f "$D/~\$"* "$D/$N.pdf"
(cd "$ROOT" && $PY docs/paper/build_paper.py "$D/$N.docx") || exit 1
open -a "Microsoft Word" "$D/$N.docx"
for i in {1..40}; do osascript -e 'tell application "Microsoft Word" to get name of every document' 2>/dev/null | grep -q "$N" && break; sleep 1; done
sleep 4
osascript -e "
with timeout of 600 seconds
tell application \"Microsoft Word\"
  save as document \"$N.docx\" file name \"$D/$N.pdf\" file format format PDF
end tell
end timeout"
for i in {1..600}; do [ -s "$D/$N.pdf" ] && break; sleep 1; done; sleep 2
if [ -n "$1" ]; then
  rm -rf "$1"; mkdir -p "$1"
  $PY -c "
import pypdfium2 as pdfium
pdf=pdfium.PdfDocument('$D/$N.pdf'); print(len(pdf),'pages')
for i in range(len(pdf)): pdf[i].render(scale=1.3).to_pil().convert('RGB').save('$1/p%02d.jpg'%(i+1), quality=85)
"
fi
