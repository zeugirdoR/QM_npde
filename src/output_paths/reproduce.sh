#!/usr/bin/env bash
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/droplet-mpl}"
cd "$(dirname "$0")"
g++ -std=c++17 -O3 -shared -fPIC amp_fast.cpp -o libamp.so
g++ -std=c++17 -O3 -shared -fPIC dy_core.cpp -o libdy.so
g++ -std=c++17 -O3 -shared -fPIC rc_core.cpp -o librc.so
g++ -std=c++17 -O3 -fopenmp-simd -shared -fPIC hm_core.cpp -o libhm.so
g++ -std=c++17 -O3 -march=native -fopenmp-simd -fPIC -shared op_core.cpp -o libop.so
g++ -std=c++17 -O3 -march=native -fopenmp-simd -fPIC -shared op_direct.cpp -o libop_direct.so
python op_verify.py
python op_gates.py
python op_circuits/verify.py --models
python op_structure.py
python op_sketch.py
if [[ "${1:-}" = "--quick" ]]; then
    python op_tune.py --read
    python op_test.py --read
    python op_test.py --read --rep
    python op_pinch.py --read
    python op_followup.py --read
    python - <<'PY'
import op_test as test,study,op_pinch
for part in ('main','rep'):
    rows=study.read('op_'+part+'.json')
    for i in [0,119,383]:
        x=test.job(rows[i])
        assert max(abs(z-x['res'][k]) for k,z in rows[i]['res'].items())<1.e-9
        if part=='main': assert abs(op_pinch.job(rows[i])['pinch']-rows[i]['res']['pinch_opt'])<1.e-10
print('Independent representative pilot fits and saved scores agree.')
PY
else
    python op_tune.py
    python op_test.py
    python op_test.py --rep
    python op_pinch.py
    python op_followup.py
fi
if [[ -f op_time.json ]]; then python op_time.py --read; fi
python op_plot.py
