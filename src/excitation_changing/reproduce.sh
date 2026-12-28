#!/usr/bin/env bash
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/droplet-mpl}"
cd "$(dirname "$0")"
g++ -std=c++17 -O3 -shared -fPIC pair_fast.cpp -o libpair.so
python pair_verify.py
python pair_gate.py
python pair_examples.py
python pair_mps.py --verify
python pair_scale.py --verify
python response.py
python pair_tune.py
python pair_test.py
python probe_test.py
python multisite.py
python wide_check.py
python pair_time.py --read
python pair_figure.py
