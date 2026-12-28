#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/droplet-mpl}"
python dg_verify.py
python dg_bound.py
python chain_programs/verify.py
python ghz_programs/verify.py
python conditional_programs/verify.py --full
python dg_test.py
python dg_blind.py
python dg_summary.py
python dg_time.py --read
python dg_plot.py
