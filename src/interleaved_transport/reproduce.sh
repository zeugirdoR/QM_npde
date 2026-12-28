#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 BLIS_NUM_THREADS=1
export MPLCONFIGDIR="${MPLCONFIGDIR:-$PWD/.mplcache}"
bash build.sh
(cd ip_gate && python -I verify.py)
python ip_check.py
python ip_programs.py
python ip_moments.py
python ipmom_local.py
python ip_risk.py
if [ "${1:-}" = "--full" ]; then
  python ip_compact.py --train
  python ip_compact.py
  python ip_fine.py
  python ip_rank.py
else
  python ip_compact.py --train --read
  python ip_compact.py --read
  python ip_fine.py --read
  python ip_rank.py --check
  python ip_rank.py --read
fi
python ip_time.py --read
python ip_summary.py
python ip_plot.py
echo 'All checks passed.'
