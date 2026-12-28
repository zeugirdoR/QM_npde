#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 BLIS_NUM_THREADS=1 OMP_NUM_THREADS=1
export MPLCONFIGDIR="${MPLCONFIGDIR:-$PWD/.mplcache}"
bash build.sh
(cd xc_gate && python -I verify.py)
python xc_data.py
python xc_verify.py
python xc_link.py
python xc_moments.py
python xc_local.py
if [ "${1:-}" = "--full" ]; then
  python xc_train.py
  python xc_test.py
  python xc_test.py --fine
  OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=6 python xc_eight.py
  python xc_refit.py
  python xc_rank.py
  python xc_pooled.py
  python xc_fitted.py
else
  python xc_train.py --read
  python xc_test.py --read
  python xc_test.py --fine --read
  python xc_eight.py --read
  python xc_refit.py --read
  python xc_rank.py --read
  python xc_pooled.py --read
  python xc_fitted.py --read
fi
python xc_sample.py --read
python xc_time.py --read
python xc_tables.py
python xc_plot.py
echo 'Checks passed.'
