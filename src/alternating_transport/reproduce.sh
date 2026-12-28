#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 BLIS_NUM_THREADS=1
export MPLCONFIGDIR="${MPLCONFIGDIR:-$PWD/.mplcache}"
bash build.sh
(cd alt_gate && python -I verify.py)
python alt_programs.py
python alt_check.py
python alt_table.py --check
python alt_table.py --read
python alt_transfer.py
if [ "${1:-}" = "--full" ]; then
  python alt_study.py
  python alt_wide.py
  python alt_confirm.py
  python alt_replication.py
  python alt_memory.py
  python alt_table.py --all
  python alt_rank.py
else
  python alt_study.py --read
  python alt_wide.py --read
  python alt_confirm.py --read
  python alt_replication.py --read
  python alt_memory.py --read
  python alt_rank.py --check
  python alt_rank.py --read
fi
python alt_time.py --read
python alt_widetime.py --read
python alt_summary.py
python alt_plot.py
echo 'Checks passed.'
