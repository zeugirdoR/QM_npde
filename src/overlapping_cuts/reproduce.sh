#!/usr/bin/env bash
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
for stage in tune benchmark size_test verify; do
    python "$stage.py"
    echo "Verified $stage"
done
python runtime.py --read
python plot.py
