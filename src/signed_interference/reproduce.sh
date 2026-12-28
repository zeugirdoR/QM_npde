#!/usr/bin/env bash
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/droplet-mpl}"
cd "$(dirname "$0")"
g++ -std=c++17 -O3 -shared -fPIC amp_fast.cpp -o libamp.so
g++ -std=c++17 -O3 -shared -fPIC s_fast.cpp -o libsigned.so
python s_gates.py
python s_examples.py
python s_tangent.py
python fourmps.py --verify
if [[ "${1:-}" = "--quick" ]]; then
    python s_tune.py --read
    python s_verify.py
    python s_test.py --read
    python s_step.py --read
    python s_wide.py --read
    python s_confirm.py --read
else
    python s_tune.py
    python s_test.py
    python s_step.py
    python s_wide.py
    python s_confirm.py
    python s_verify.py
fi
python s_time.py --read
python s_confirm_time.py --read
python s_figure.py
