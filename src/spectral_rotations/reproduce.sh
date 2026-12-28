#!/usr/bin/env bash
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
for stage in train_spin train_return evaluate check_spin; do
    python "$stage.py"
    echo "Verified $stage"
done
python clock_spin.py --read
python single_cost.py --read
python plot_spin.py
