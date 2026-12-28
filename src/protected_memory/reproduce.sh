#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 BLIS_NUM_THREADS=1
export MPLCONFIGDIR="${MPLCONFIGDIR:-$PWD/.mpl-cache}"
export GUARD_WORKERS="${GUARD_WORKERS:-4}"
bash build.sh
(cd guard_gate && python -I verify.py)
python guard_check.py
python guard_rank.py --check
if [[ "${1:-}" == --full ]]; then
   python check_weights.py
   python guard_study.py
   python guard_connected.py
   python guard_retune.py
   python guard_shots.py
   python guard_rank.py
   python guard_cone.py
else
   python guard_study.py --read
   python guard_connected.py --read
   python guard_retune.py --read
   python guard_shots.py --read
   python guard_rank.py --read
   python guard_cone.py --read
fi
python guard_time.py --read
python guard_retune_time.py --read
python guard_plot.py
echo 'Checks passed.'
