#!/usr/bin/env bash
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
for stage in tune4 study4 eighth verify4 audit4; do
    python "$stage.py"
    echo "Verified $stage"
done
