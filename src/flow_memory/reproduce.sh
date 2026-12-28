#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 BLIS_NUM_THREADS=1
export MPLCONFIGDIR="${MPLCONFIGDIR:-$PWD/.mpl-cache}"
export FLOW_WORKERS="${FLOW_WORKERS:-4}"
bash build.sh
(cd flow_gate && python -I verify.py)
python flow_check.py
python flow_demo.py
python -I demo/decode.py
python flow_rank.py --check
python flow_current.py
if [[ "${1:-}" == --full ]]; then
    python check_weights.py
    python flow_study.py
    python flow_scan.py
    python flow_small.py
    python flow_rank.py
else
    python flow_study.py --read
    python flow_scan.py --read
    python flow_small.py --read
    python flow_rank.py --read
fi
python flow_time.py --read
python flow_plot.py
echo 'Checks passed.'
