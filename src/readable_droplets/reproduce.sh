#!/usr/bin/env bash
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/droplet-mpl}"
cd "$(dirname "$0")"
g++ -std=c++17 -O3 -shared -fPIC pair_fast.cpp -o libpair.so
g++ -std=c++17 -O3 -shared -fPIC read_fast.cpp -o libread.so
python read_gate.py
python all_mps.py --verify
python read_examples.py
python read_tune.py
python read_test.py
python ranks.py
python pairwise.py
python read_wide.py
python wide_rank.py
python refine.py
python read_time.py --read
python read_bounds.py
python read_figure.py
