#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 BLIS_NUM_THREADS=1
export MPLCONFIGDIR="${MPLCONFIGDIR:-$PWD/.mpl-cache}"
export WEAK_WORKERS="${WEAK_WORKERS:-4}"
bash build.sh
(cd weak_gate && python -I verify.py)
python weak_check.py
python weak_demo.py
python -I demo/decode.py
python weak_rank.py --check
python weak_response.py
if [[ "${1:-}" == --full ]]; then
    python check_weights.py
    python weak_study.py
    python weak_scan.py
    python weak_rank.py
else
    python weak_study.py --read
    python weak_scan.py --read
    python weak_rank.py --read
fi
python weak_time.py --read
python weak_plot.py
echo 'Checks passed.'
