#!/bin/zsh
# Builds the report, fills the contents-table page numbers, and exports the PDF with Microsoft Word (macOS).
#   zsh docs/report/render_report.sh [folder-for-page-images]
setopt null_glob
ROOT=${0:A:h:h:h}
D=$ROOT/docs/report
N=VIGIL_Capstone_Report
PY=$ROOT/.venv/bin/python
IMG=$1

export_pdf() {
  # close only the report if Word already has it open; other documents are left alone
  osascript -e "tell application \"Microsoft Word\" to if (exists document \"$N.docx\") then close document \"$N.docx\" saving no" >/dev/null 2>&1
  sleep 2
  rm -f "$D/~\$"* "$D/$N.pdf"
  (cd "$ROOT" && $PY docs/report/build_report.py "$D/$N.docx") || exit 1
  open -a "Microsoft Word" "$D/$N.docx"
  for i in {1..40}; do osascript -e 'tell application "Microsoft Word" to get name of every document' 2>/dev/null | grep -q "$N" && break; sleep 1; done
  sleep 4
  osascript -e "
  with timeout of 600 seconds
  tell application \"Microsoft Word\"
    set d to document \"$N.docx\"
    save as d file name \"$D/$N.pdf\" file format format PDF
  end tell
  end timeout"
  for i in {1..60}; do [ -s "$D/$N.pdf" ] && break; sleep 1; done
  sleep 3
}

# pass 1 lays out the pages, pass 2 writes the page numbers read from pass 1 into the contents tables
for pass in 1 2; do
  export_pdf
  $PY "$D/update_toc_pages.py" "$D/$N.pdf"
done
cp "$D/toc_pages.json" "$D/.toc_pages_prev.json"
$PY "$D/update_toc_pages.py" "$D/$N.pdf" >/dev/null
cmp -s "$D/toc_pages.json" "$D/.toc_pages_prev.json" && echo "page numbers stable" || { echo "page numbers moved: one more pass"; export_pdf; }
rm -f "$D/.toc_pages_prev.json"

if [ -n "$IMG" ]; then
  rm -rf "$IMG" && mkdir -p "$IMG"
  $PY -c "
import pypdfium2 as pdfium
pdf=pdfium.PdfDocument('$D/$N.pdf'); print(len(pdf),'pages')
for i in range(len(pdf)): pdf[i].render(scale=1.0).to_pil().convert('RGB').save('$IMG/p%02d.jpg'%(i+1), quality=80)
"
fi
