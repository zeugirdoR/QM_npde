#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 BLIS_NUM_THREADS=1
export MPLCONFIGDIR="${MPLCONFIGDIR:-$PWD/.mpl-cache}"
export TWIN_WORKERS="${TWIN_WORKERS:-4}"
bash build.sh
(cd twin_gate && python -I verify.py)
python twin_check.py
python twin_risk.py
if [[ "${1:-}" == --full ]]; then
  python twin_study.py
  python twin_follow.py
  python twin_shots.py
  python twin_budget.py
  python twin_sim.py
else
  python twin_follow.py --read
  python twin_shots.py --read
  python twin_budget.py --read
  python twin_sim.py --check
  python twin_sim.py --read
fi
python twin_time.py --read
python twin_summary.py
python twin_plot.py
echo 'Checks passed.'
