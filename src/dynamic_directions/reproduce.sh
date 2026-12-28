#!/usr/bin/env bash
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/droplet-mpl}"
cd "$(dirname "$0")"
g++ -std=c++17 -O3 -shared -fPIC amp_fast.cpp -o libamp.so
g++ -std=c++17 -O3 -shared -fPIC dy_core.cpp -o libdy.so
python dy_verify.py
python dy_gates.py
python dy_examples.py
python dy_replay.py
python dy_rank.py
python dy_dense.py
if [[ "${1:-}" = "--quick" ]]; then
    python dy_tune.py --read
    python dy_test.py --read
    python dy_rep.py --read
    python - <<'PY'
import dy_test,dy_rep,study,dy_time
for mod,file in ((dy_test,'dy_results.json'),(dy_rep,'dy_rep.json')):
    for r in study.read(file)[::len(study.read(file))//4]:
        q=mod.job(r)
        assert max(abs(v-q['res'][k]) for k,v in r['res'].items())<2.e-9
print('Recomputed representative fits match the snapshots.')
PY
else
    python dy_tune.py
    python dy_test.py
    python dy_rep.py
fi
python dy_time.py --read
python dy_plot.py
