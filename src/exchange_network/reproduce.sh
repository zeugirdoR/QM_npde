#!/usr/bin/env bash
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/droplet-mpl}"
cd "$(dirname "$0")"
python network_gate.py
python mesh_gate.py
python examples.py
python mesh.py
python - <<'PY'
import network_scale,network_sample
print(network_scale.verify())
print(network_sample.exhaustive())
PY
python calibrate.py
python evaluate_net.py
python evaluate_mesh.py
python dephase_check.py
python tune_mesh.py
python net_time.py --read
python mesh_time.py --read
python figure.py
