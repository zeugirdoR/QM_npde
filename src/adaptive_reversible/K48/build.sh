#!/bin/sh
set -eu
python3 scoretable.py
pdflatex -halt-on-error -interaction=nonstopmode report.tex > build.log
pdflatex -halt-on-error -interaction=nonstopmode report.tex > build.log
grep -E 'Overfull|Warning:|Output written' build.log
pdftotext -layout report.pdf report.txt
pdftoppm -scale-to 1000 -png report.pdf page
