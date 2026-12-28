#!/usr/bin/env bash
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/droplet-mpl}"
cd "$(dirname "$0")"
g++ -std=c++17 -O3 -shared -fPIC read_fast.cpp -o libread.so
g++ -std=c++17 -O3 -shared -fPIC amp_fast.cpp -o libamp.so
python read_gate.py
python amp_witness.py
python amp_examples.py
python fourmps.py --verify
python amp_tune.py
python amp_test.py
python amp_effect.py
python amp_bridge.py
if [[ "${1:-}" != "--primary" ]]; then
    python amp_wide.py
    python amp_cert.py
else
    python amp_wide.py --read
    python amp_cert.py --read
fi
python amp_time.py --read
python amp_figure.py
