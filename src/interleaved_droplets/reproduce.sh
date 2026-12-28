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
g++ -std=c++17 -O3 -march=native -fopenmp-simd -fPIC -shared il_core.cpp -o libil.so
python il_verify.py
python il_gates.py
python il_circuits/verify.py --models
python il_structure.py
python il_sketch.py
if [[ "${1:-}" = "--quick" ]]; then
    python il_tune.py --read
    python il_test.py --read
    python il_test.py --rep --read
    python il_test.py --large --read
    python il_controls.py --read
    python il_wide.py --read
    python - <<'PY'
import il_test as test,study,il_controls
for part in ('main','rep'):
    rows=study.read('il_'+part+'.json')
    for i in [0,195,383]:
        x=test.job(rows[i])
        assert max(abs(z-x['res'][k]) for k,z in rows[i]['res'].items())<1.e-9
        assert abs(il_controls.job(rows[i])['res']['net']-x['res']['net'])<1.e-9
print('Representative raw-data fits agree with the saved scores.')
PY
else
    python il_tune.py
    python il_test.py
    python il_test.py --rep
    python il_test.py --large
    python il_controls.py
    python il_wide.py
fi
if [[ -f il_time.json ]]; then python il_time.py --read; fi
python il_plot.py
