#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
python3 ../paper/make_tables.py >/dev/null   # regenerate tables + macros from results/
cp ../paper/macros.tex .
cp ../paper/tables/*.tex tables/
latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex >/dev/null 2>&1 || {
  echo "latexmk problems; log tail:"; tail -40 main.log; exit 1; }
cp -f main.log build.log 2>/dev/null || true
latexmk -c >/dev/null 2>&1 || true
echo "built: $(pwd)/main.pdf"
