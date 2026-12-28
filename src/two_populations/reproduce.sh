#!/usr/bin/env bash
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/droplet-mpl}"
cd "$(dirname "$0")"
g++ -std=c++17 -O3 -shared -fPIC amp_fast.cpp -o libamp.so
g++ -std=c++17 -O3 -shared -fPIC s_fast.cpp -o libsigned.so
g++ -std=c++17 -O3 -shared -fPIC tp_exchange.cpp -o libtp.so
python tp_gates.py
python tp_examples.py
python tp_verify.py
if [[ "${1:-}" = "--quick" ]]; then
    python tp_tune.py --read
    python tp_test.py --read
    python tp_rep.py --read
    python - <<'PY'
import tp_test,tp_rep,study
for mod,file in ((tp_test,'tp_results.json'),(tp_rep,'tp_rep.json')):
    for r in study.read(file)[::len(study.read(file))//4]:
        q=mod.job(r)
        assert max(abs(v-q['res'][k]) for k,v in r['res'].items())<2.e-9
print('Fresh fits agree with stored scores.')
PY
else
    python tp_tune.py
    python tp_test.py
    python tp_rep.py
fi
python tp_time.py --read
python tp_rep_time.py --read
python tp_figure.py
