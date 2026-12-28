#!/usr/bin/env bash
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
for test in tune experiment growth pair_tune finite checks transfer; do
    python "$test.py"
    echo "Verified $test"
done
