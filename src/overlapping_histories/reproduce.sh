#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 BLIS_NUM_THREADS=1
export MPLCONFIGDIR="${MPLCONFIGDIR:-$PWD/.mplcache}"
g++ -O3 -march=native -std=c++17 -fopenmp -shared -fPIC mh_core.cpp -o libmh.so
(cd interferometer_programs && python -I verify.py)
python mh_data.py
python mh_verify.py
python mh_probe.py
python mh_symmetry.py
if [ "${1:-}" = "--full" ]; then
  python mh_tune.py
  python mh_test.py
  OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=6 python mh_test.py --fine
  OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=6 python mh_shots.py
  python mh_rank.py
  python mh_active.py
  python mh_ensemble.py
else
  python mh_tune.py --read
  python mh_test.py --read
  python mh_test.py --fine --read
  python mh_shots.py --read
  python mh_rank.py --read
  python mh_active.py --read
  python mh_ensemble.py --read
fi
python mh_time.py --read
python mh_fine_time.py --read
python mh_compare.py
python mh_tables.py
python mh_plot.py
echo 'Checks passed.'
