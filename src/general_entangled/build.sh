set -e
for n in 1 2; do pdflatex -interaction=nonstopmode -halt-on-error general_entangled.tex > typeset.log || { tail -25 typeset.log; exit 1; }; done
grep -E 'Overfull|Underfull|Warning|written on' typeset.log || true
pdftoppm -png -scale-to 1040 general_entangled.pdf proof
pdftotext -layout general_entangled.pdf textcheck.txt
python3 - <<'PY'
from pathlib import Path
for i,p in enumerate(Path('textcheck.txt').read_text().split('\f')):
    lines=[l for l in p.splitlines() if l.strip()]
    if lines: print(i+1,len(lines),lines[1][:60],lines[-2][:72])
PY
