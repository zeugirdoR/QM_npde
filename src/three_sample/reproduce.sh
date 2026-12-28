#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 BLIS_NUM_THREADS=1
export MPLCONFIGDIR="${MPLCONFIGDIR:-$PWD/.mpl-cache}"
export TRI_WORKERS="${TRI_WORKERS:-4}"
bash build.sh
(cd tri_gate && python -I verify.py)
python tri_check.py
python tri_demo.py
python -I demo/decode.py
python tri_rank.py --check
python tri_phase.py
if [[ "${1:-}" == --full ]]; then
    python check_weights.py
    python tri_study.py
    python tri_scan.py
    python tri_follow.py
    python tri_rank.py
else
    python tri_study.py --read
    python tri_scan.py --read
    python tri_follow.py --read
    python tri_rank.py --read
fi
python tri_time.py --read
python tri_plot.py
echo 'Checks passed.'
