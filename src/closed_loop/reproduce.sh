#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 BLIS_NUM_THREADS=1
export MPLCONFIGDIR="${MPLCONFIGDIR:-$PWD/.mplcache}"
bash build.sh
(cd loop_gate && python -I verify.py)
python loop_programs.py
python loop_check.py
python loop_risk.py
if [ "${1:-}" = "--full" ]; then
  python loop_study.py
  python loop_deep.py
  python loop_budget.py
  python loop_sim.py
else
  python loop_deep.py --read
  python loop_budget.py --read
  python loop_sim.py --check
  python loop_sim.py --read
fi
python loop_summary.py
python loop_time.py --read
python loop_plot.py
echo 'Checks passed.'
