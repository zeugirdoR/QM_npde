#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 BLIS_NUM_THREADS=1
export MPLCONFIGDIR="${MPLCONFIGDIR:-$PWD/.mplcache}"
bash build.sh
(cd group_gate && python -I verify.py)
python grp_programs.py
python grp_check.py
python grp_degree.py
python grprank_wide.py
if [ "${1:-}" = "--full" ]; then
  python grp_study.py
  python grp_fitted.py
  python grp_rank.py
  python grp_risk.py
else
  python grp_study.py --read
  python grp_fitted.py --read
  python grp_rank.py --check
  python grp_rank.py --read
  python grp_risk.py --read
fi
python grp_time.py --read
python grp_summary.py
python grp_plot.py
echo 'Checks passed.'
