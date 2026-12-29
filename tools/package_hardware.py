"""Build a portable, offline-verifiable subset of the IBM Fez study.

Run from anywhere with Python 3.10+. Only the explicitly listed public files
are copied. The archive does not include a Qiskit account or local setup tools.
"""
from hashlib import sha256
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "hardware/IBM_Fez_Droplet_experiment.zip"
FILES = """
hardware/README.md
hardware/OFFLINE.md
hardware/IBM_Fez_Droplet_results.pdf
hardware/actual/hardware.json
hardware/actual/ibm_verification.json
hardware/actual/coherent.json
hardware/actual/dephased.json
hardware/results/offline.json
hardware/results/cpu_recheck.json
hardware/benchmark.py
hardware/check_ibm_layout.py
hardware/independent.py
hardware/make_hardware_pdf.py
hardware/openplan.py
hardware/requirements.txt
hardware/verify.py
hardware/verify_ibm.py
tools/verify_hardware.py
examples/three_sample/reference.json
encoding/hybrid.py
encoding/demo.csv
encoding/demo_modes.json
encoding/demo_state.json
encoding/seven.qasm
encoding/counts.json
encoding/decoded.json
encoding/three_sample/fast_control.py
encoding/three_sample/model.py
encoding/three_sample/roots.py
encoding/three_sample/sectors.py
encoding/three_sample/study.py
encoding/three_sample/tri.py
encoding/three_sample/tri_gate/build.py
encoding/three_sample/tri_policy.json
encoding/three_sample/turns.py
""".split()
README = """# IBM Fez experiment

Open the [report](hardware/IBM_Fez_Droplet_results.pdf) or the
[study guide](hardware/README.md). To verify the archived IBM results with
Python 3.10 or later, run the following command from this directory.

~~~sh
python3 -I tools/verify_hardware.py
~~~

The check runs offline and uses the standard library. The guide explains
how to regenerate the samples, recheck the bootstrap intervals and rerun
the circuit simulations. The hardware submissions require an explicit flag.

The complete project is at [QM_npde](https://github.com/zeugirdoR/QM_npde).
"""


def build():
    records = {name: (ROOT / name).read_bytes() for name in FILES}
    records["README.md"] = README.encode()
    records["SHA256SUMS"] = "".join(
        f"{sha256(data).hexdigest()}  {name}\n" for name, data in sorted(records.items())
    ).encode()
    with ZipFile(DEST, "w") as archive:
        for name, data in sorted(records.items()):
            info = ZipInfo("IBM_Fez_Droplet/" + name, (2026, 12, 29, 0, 0, 0))
            info.create_system = 3
            info.external_attr = 0o100644 << 16
            archive.writestr(info, data, compress_type=ZIP_DEFLATED, compresslevel=9)
    print(f"Wrote {len(records)} files to {DEST.name}")


if __name__ == "__main__":
    build()
