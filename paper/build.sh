#!/usr/bin/env bash
# Regenerate tables from results/, then build the PDF.
set -euo pipefail
cd "$(dirname "$0")"
python3 make_tables.py
latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex >/dev/null 2>&1 || {
  echo "latexmk reported problems; showing the log tail:"; tail -40 main.log; exit 1; }
cp -f main.log build.log 2>/dev/null || true   # keep the log; latexmk -c would delete it
latexmk -c >/dev/null 2>&1 || true
echo "built: $(pwd)/main.pdf"

# DOCX export: flatten the IEEE source (pandoc cannot read IEEEtran markup, does not
# follow \input, and drops macros used inside math), then convert.
if command -v pandoc >/dev/null; then
  python3 make_docx_src.py >/dev/null
  pandoc docx_src.tex -o main.docx --from=latex --to=docx --number-sections
  echo "built: $(pwd)/main.docx"
else
  echo "pandoc not found - skipped main.docx"
fi
