#!/bin/bash
# regenerate tables + figures from results, then compile main.pdf
cd /storage/shikhar/visapp_pos/code && python 09_tables.py >/dev/null && python 08_figs.py >/dev/null
cd /storage/shikhar/visapp_pos/paper
pdflatex -interaction=nonstopmode main >/dev/null; bibtex main >/dev/null; pdflatex -interaction=nonstopmode main >/dev/null; pdflatex -interaction=nonstopmode main >/dev/null
grep -E "^!" main.log | head -5
echo "pages: $(pdfinfo main.pdf | grep Pages | awk '{print $2}')"
