#!/usr/bin/env bash
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
for stage in calibrate combo train_cycle trials run_cycle verify verify_cycle; do
    python "$stage.py"
    echo "Verified $stage"
done
python costs.py --read
python costs.py --cycle --read
python plot_cycle.py
