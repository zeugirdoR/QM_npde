#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 BLIS_NUM_THREADS=1
export MPLCONFIGDIR="${MPLCONFIGDIR:-$PWD/.mpl-cache}"
export HYPER_WORKERS="${HYPER_WORKERS:-4}"
bash build.sh
(cd hyper_gate && python -I verify.py)
python hyper_check.py
python hyper_extract.py
python hyper_rank.py --checks
python hyper_sim.py
if [[ "${1:-}" == --full ]]; then
    python check_weights.py
    python hyper_study.py
    python hyper_global.py
    python hyper_connected.py
else
    python hyper_study.py --read
    python hyper_global.py --read
    python hyper_connected.py --read
fi
python hyper_time.py --read
python hyper_nettime.py --read
python hyper_plot.py
echo 'Checks passed.'
