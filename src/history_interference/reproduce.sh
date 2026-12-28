#!/usr/bin/env bash
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/droplet-mpl}"
cd "$(dirname "$0")"
g++ -std=c++17 -O3 -shared -fPIC amp_fast.cpp -o libamp.so
g++ -std=c++17 -O3 -shared -fPIC dy_core.cpp -o libdy.so
g++ -std=c++17 -O3 -shared -fPIC rc_core.cpp -o librc.so
python rc_verify.py
python rc_gates.py
python rc_examples.py
python rc_replay.py
python rc_paths.py
if [[ "${1:-}" = "--quick" ]]; then
    python rc_tune.py --read
    python rc_test.py --read
    python rc_rep.py --read
    python rc_broad.py --read
    python - <<'PY'
import rc_test,rc_rep,study,rc_time,rc_broad
for mod,file in ((rc_test,'rc_results.json'),(rc_rep,'rc_rep.json')):
    for r in study.read(file)[::len(study.read(file))//4]:
        q=mod.job(r)
        assert max(abs(v-q['res'][k]) for k,v in r['res'].items())<2.e-9
rc_broad.job(study.read('rc_results.json')[0])
print('Recomputed representative fits match the snapshots.')
PY
else
    python rc_tune.py
    python rc_test.py
    python rc_rep.py
    python rc_broad.py
fi
python rc_time.py --read
python rc_plot.py
