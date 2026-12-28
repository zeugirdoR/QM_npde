set -e
for n in 1 2; do pdflatex -interaction=nonstopmode -halt-on-error local_droplets.tex > typeset.log || { tail -25 typeset.log; exit 1; }; done
grep -E 'Overfull|Underfull|Warning|written on' typeset.log || true
pdftoppm -png -scale-to 1040 local_droplets.pdf proof
pdftotext -layout local_droplets.pdf textcheck.txt
python3 - <<'PY'
from pathlib import Path
for i,p in enumerate(Path('textcheck.txt').read_text().split('\f')):
    lines=[l for l in p.splitlines() if l.strip()]
    if lines: print(i+1,len(lines),lines[1][:60],lines[-2][:72])
PY
