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
g++ -std=c++17 -O3 -march=native -fopenmp-simd -fPIC -shared ho_core.cpp -o libho.so
g++ -std=c++17 -O3 -march=native -fopenmp-simd -fPIC -shared ho_sparse.cpp -o libho_sparse.so
python ho_verify.py
python ho_structure.py
python ho_sparse.py
python echo_programs/verify.py --models
python ho_programs/verify.py --models
mode=()
if [[ "${1:-}" = "--quick" ]]; then mode=(--read); fi
python ho_tune.py "${mode[@]}"
python ho_opt.py "${mode[@]}"
python ho_test.py "${mode[@]}"
python ho_test.py --repeat "${mode[@]}"
python ho_compact.py "${mode[@]}"
python ho_residual.py "${mode[@]}"
if [[ "${1:-}" = "--quick" ]]; then
python - <<'PY'
import ho_test as job,ho_compact as c,ho_residual as r,study
for idx in (0,196,383,414,604,740):
    p=study.read('ho_'+('main' if idx<384 else 'repeat')+'.json')[idx%384]
    for a,b in [(job.job(p),p),(c.job_sparse(p),study.read('ho_compact.json')[idx]),(r.job_odd(p),study.read('ho_residual.json')[idx])]:
        assert a['seed']==b['seed'] and max(abs(v-b['res'][k]) for k,v in a['res'].items())<2.e-9
print('Six representative raw-data fits and both additional diagnostics checked.')
PY
fi
python ho_time.py --read
python ho_plot.py
