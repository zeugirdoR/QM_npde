#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 BLIS_NUM_THREADS=1 OMP_NUM_THREADS=1
export MPLCONFIGDIR="${MPLCONFIGDIR:-$PWD/.mplcache}"
bash build.sh
(cd pair_gate && python -I verify.py)
python pair_data.py
python pair_check.py
python pair_verify.py
python pair_gaussian.py
if [ "${1:-}" = "--full" ]; then
  python pair_train.py
  python pair_test.py
  python pair_test.py --fine
  python pair_budget.py
  python pair_rank.py
  python pair_typical.py
  python pair_fitted.py
else
  python pair_train.py --read
  python pair_test.py --read
  python pair_test.py --fine --read
  python pair_budget.py --read
  python pair_rank.py --read
  python pair_typical.py --read
  python pair_fitted.py --read
fi
python pair_time.py --read
python pair_tables.py
python pair_plot.py
echo "Checks passed."
