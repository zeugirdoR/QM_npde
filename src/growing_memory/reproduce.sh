#!/usr/bin/env bash
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/droplet-mpl}"
cd "$(dirname "$0")"
g++ -std=c++17 -O3 -shared -fPIC amp_fast.cpp -o libamp.so
g++ -std=c++17 -O3 -shared -fPIC dy_core.cpp -o libdy.so
g++ -std=c++17 -O3 -shared -fPIC rc_core.cpp -o librc.so
g++ -std=c++17 -O3 -fopenmp-simd -shared -fPIC hm_core.cpp -o libhm.so
python hm_verify.py
python hm_fast.py
python hm_gates.py
python memory_circuits/verify.py --models
python hm_rank.py
if [[ "${1:-}" = "--quick" ]]; then
    for module in rc_tune hm_tune hm_test hm_rep hm_eight hm_trunc; do python "$module.py" --read; done
    python - <<'PY'
import hm_test,hm_rep,hm_eight,hm_trunc,study
for mod,file in ((hm_test,'hm_results.json'),(hm_rep,'hm_rep.json'),(hm_eight,'hm_eight.json'),(hm_trunc,'hm_trunc.json')):
    rows=study.read(file)
    for i in [0,len(rows)//4,len(rows)//2,len(rows)-1]:
        q=mod.job(rows[i] if mod!=hm_trunc else study.read('hm_results.json')[i])
        assert max(abs(v-q['res'][k]) for k,v in rows[i]['res'].items())<2.e-9
print('Recomputed representative fits match the snapshots.')
PY
else
    for module in rc_tune hm_tune hm_test hm_rep hm_eight hm_trunc; do python "$module.py"; done
fi
python hm_time.py --read
python hm_eight_time.py --read
python hm_plot.py
