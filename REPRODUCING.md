# Reproducing the progress report

The [paper](paper/progress.pdf) synthesizes several lines of work. Each original experiment has its own source, reference outputs and assumptions. Files with identical names in different packages may implement different models. Extract each ZIP into a separate directory.

## Adaptive quantum estimation on IBM Kingston

The [standalone paper](paper/adaptive_reversible.pdf) covers a 24-source development experiment and a blinded 48-source replication. For a standard-library check of the published records, run the following command from the repository root.

~~~sh
python3 -I src/adaptive_reversible/verify_release.py
~~~

The [offline reproduction guide](src/adaptive_reversible/README.md) includes count-level refits, Qiskit statevector checks, the paired bootstrap, all 512 additional classical draws, the exchange-bias calculation, figure generation and the paper build. [The frozen protocol](src/adaptive_reversible/K48/protocol.md) defines the accuracy and timing criteria. No live device access is needed. The checks below apply to the earlier progress report.

## 1. Check the records without executing the study programs

From the root of a clean checkout, use Python 3.10 or later. The three verification scripts use the standard library and read local files only. The optional first command checks file integrity on systems with GNU coreutils.

~~~sh
sha256sum --check --quiet SHA256SUMS
python3 -I tools/verify_results.py
python3 -I tools/verify_encoding.py
python3 -I tools/verify_hardware.py
~~~

The hardware check independently decodes 50 densities from the saved CPU pilots and 3,200 raw words, checks the two job records, and rescores the 24 known-law datasets. It checks the archived interval endpoints against the paper. The numerical replay in section 6 regenerates the bootstrap draws. Offline verification cannot certify the proofs or repeat a physical experiment.

| Paper location | Record or calculation | Study package |
|---|---|---|
| Section 1 | Whole-root learning, sparse simulation and 35 small programs | [Full root](studies/full_root_experiment.zip) |
| Figure 1 and section 2 | Parity masks, per-fit losses and strong versus weak signals in `dg_results.json` | [Growing order](studies/growing_order_droplets.zip) |
| Section 2 | 48D directional routing, forest control and out-of-bank trials in `high.json` | [Momentum](studies/momentum_droplets.zip) |
| Table 1 | Raw test and repeat scores and timing rows in `weak_*.json` and `tri_*.json` | [Weak interaction](studies/weak_memory.zip) and [butterfly](studies/three_sample.zip) |
| Table 2 | Separate 240-dataset mode selection comparison in the butterfly follow-up | [Butterfly](studies/three_sample.zip) and [analysis](studies/three_sample.md) |
| Table 3 | Optical bounds from `reference/comparison.txt` | [Optical sensing](studies/oscillator_lab.zip) |
| Section 5 | Four-direction comparison from `reference/four.txt` | [Matched photon budgets](studies/squeezed_benchmark.zip) |
| Section 9, Table 7 and Figure 3 | Mean population Hellinger scores and paired comparisons on 24 samples | [Hardware and CPU fits](hardware/actual/hardware.json) |
| Section 10, Tables 8 and 9 | Means within each law and timing breakdowns for both physical jobs | [Coherent](hardware/actual/coherent.json) · [Dephased](hardware/actual/dephased.json) · [Second retrieval](hardware/actual/ibm_verification.json) |
| Section 11 | Local Hessian pilot at an anisotropic peak | [Hessian](studies/hessian_droplets.zip) |

The original summary script checks Figure 1, the directional experiment, Table 1 and the reductions in section 5. For the remaining results use the linked derivations and study-specific scripts. The [original square-root rotation package](studies/root_circuit.zip) studies a different finite model from the consistent construction in section 1.

## 2. Decode one circuit

~~~sh
python3 -I examples/three_sample/decode.py
~~~

This reads the provided counts. To substitute counts from the [OpenQASM 2 program](examples/three_sample/threefold.qasm), pass a path to a JSON object mapping seven-bit strings to counts. Put wire zero at the right. Retain all outcomes. The decoder reports means, gains and eight cell masses. Multiply each mass by eight to obtain the piecewise constant density height on the unit cube. See the [worked example](examples/three_sample/README.md). This example has seven qubits. Table 1 used fifteen active modes for the connected butterfly.

## 3. Rerun selected simulations

The original numerical environment used Linux and Python 3.12. Some studies require a C++17 compiler, Bash, NumPy, SciPy and Matplotlib. Consult the package README and requirements before running it. The following commands assume GNU tools and an activated environment with the indicated packages installed. Use a fresh temporary directory since reruns can replace output files.

~~~sh
scratch=$(mktemp -d)
for study in three_sample growing_order_droplets weak_memory full_root_experiment squeezed_benchmark oscillator_lab
do
    unzip -q "studies/$study.zip" -d "$scratch/$study"
done
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
(cd "$scratch/three_sample" && sha256sum --check --quiet SHA256SUMS && bash reproduce.sh)
(cd "$scratch/weak_memory" && sha256sum --check --quiet SHA256SUMS && bash reproduce.sh)
(cd "$scratch/growing_order_droplets" && sha256sum --check --quiet SHA256SUMS && bash reproduce.sh)
(cd "$scratch/full_root_experiment" && sh build.sh && python3 audit.py && python3 report.py)
(cd "$scratch/oscillator_lab" && python3 comparison.py)
(cd "$scratch/squeezed_benchmark" && python3 four.py && python3 verify.py)
~~~

The quick butterfly and weak-interaction runs check gates, validate calculations and summarize stored records. Their `bash reproduce.sh --full` modes regenerate the primary studies and cost more time. Run timing programs separately following each README. The optical verification uses synthetic observations. The compressed studies are the reference versions. The [source tree](src/) is a browsing mirror that omits data, circuits, figures and saved results. The [photonic cross-check](studies/check_photonic.py) additionally tests the five-mode case against [stored optical programs](studies/photonic_programs.json).

## 4. Interpret timings and loss

The two studies in Table 1 each use two disjoint cohorts of 240 primary datasets. Every one of 15 law-by-size combinations contributes 32 fits. Separate 12D stress tests are excluded from the aggregate. Scores are mean unsquared Hellinger distances against continuous truth. The comparator settings and pointwise interval conventions are described in [the weak study](studies/weak_memory.md) and [the butterfly study](studies/three_sample.md).

The CPU statistic is the median over 30 balanced datasets of the median of three timed trials after a warmup. Fitting and 1,024 queries are timed. Offline calibration, truth integration, compilation and device access are excluded. CPU simulation time cannot estimate quantum hardware runtime. Directional routing uses a separate 24-case comparison at 48 dimensions. Optical comparisons count scheduled physical exposures and use integrated squared error.

## 5. From CSV observations to gate counts and decoded probabilities

Sections 6–8 of the paper introduce three different costs. Table 4 counts full-state preparation, Table 5 times classical feature preparation and decoding, and Table 6 counts gates after hardware mapping. Figure 2 compares decoded outputs with the ideal decoder output for a single fixed sample. Those distances answer a different question from the population Hellinger scores in Table 1.

### Reproduce the seven-qubit input and the 12-qubit loader

Use a Python 3.12 environment with NumPy and SciPy. The commands below run from the repository root. The supplied CSV and counts are synthetic. Keep private rows, generated programs and saved decoder states in a private location. The repository ignores the top-level build folder.

~~~sh
mkdir -p build/encoding
python3 encoding/hybrid.py encode encoding/demo.csv --bits 1 --modes encoding/demo_modes.json --output build/encoding
python3 encoding/hybrid.py decode build/encoding/state.json encoding/counts.json > build/encoding/decoded.json
python3 tools/check_input_path.py
python3 encoding/load_histogram.py --check -o build/encoding/demo12.qasm
~~~

The first two commands recreate [seven.qasm](encoding/seven.qasm) up to numerical precision and recover [eight masses and density heights](encoding/decoded.json). The saved [wire order](encoding/demo_modes.json) resolves near ties reproducibly. For independent observations omit the demo modes and use the resulting state with the matching terminal counts. The [encoder guide](encoding/README.md) describes coordinate scaling, bit ordering and grid limits.

The final command checks three seeded 4,096-cell histograms and emits the largest sample's empirical-root circuit. The [recorded checks](encoding/loader_checks.txt) cover preparation before smoothing. The explicit statevector check requires at most 12 address bits. Export alone accepts up to 20.

### Rerun the classical timing and 15-qubit checks

Extract [the butterfly package](studies/three_sample.zip) and use its numerical dependencies and a C++17 compiler. These commands use a writable copy. They never submit a quantum job.

~~~sh
scratch=$(mktemp -d)
unzip -q studies/three_sample.zip -d "$scratch/tri"
(cd "$scratch/tri" && bash build.sh)
python3 encoding/input_audit.py "$scratch/tri"
python3 tools/check_input_path.py --study "$scratch/tri"
~~~

[Original host times](encoding/input_audit.txt) supply Table 5. A [repeat run](encoding/input_audit_repeat.txt) shows ordinary timing variation. Each sample size has ten examples across five families at 4,096 cells. Timing uses the archived compiled decoder with cached inputs, excluding the simulator. The portable CSV wrapper implements the budget projection in NumPy. The final check compares 64 identical simulated measurement words and the same wire assignment for one four-dimensional periodic chain at each sample size. See [the input checks](encoding/input_path_checks.txt).

### Reproduce compilation and the noise sensitivity check

Use a separate environment with Python 3.12 and the [recorded numerical and Qiskit versions](encoding/requirements-models.txt). The compiler and noise check access local models only. No API key or processor reservation is needed.

~~~sh
mkdir -p build/encoding
python3 tools/check_input_path.py --statevectors
python3 encoding/compile_cost.py . > build/encoding/compiled.csv
python3 encoding/noise_check.py . > build/encoding/noise.txt
~~~

Compare with the [48 mapping records](encoding/compiled.csv) and [noise summaries](encoding/noise.txt). The complete mapping file contains eight logical programs, two offline backends and three transpiler seeds. Table 6 summarizes five programs, including three fitted sample sizes. The other three files cover the controller and amplified root examples. A different compiler, seed or calibration snapshot can change routing and gate counts.

Each noisy seven-qubit output law was estimated using 262,144 simulated shots. At each smaller budget, 600 multinomial resamples of the estimated law were decoded. This procedure isolates the effect on the fitted distribution under the chosen models. It gives no timing or fidelity measurement for a live device.

## 6. Reproduce the IBM Fez comparison offline

Use the [hardware study](hardware/) for the full protocol, the [two-page note](hardware/IBM_Fez_Droplet_results.pdf) for the results and the [self-contained ZIP](hardware/IBM_Fez_Droplet_experiment.zip) for a portable copy. From the repository root, a Python 3.12 environment with the recorded package versions can regenerate the inputs and scores without a cloud account.

~~~sh
python3.12 -m venv build/fez-env
build/fez-env/bin/python -m pip install -r hardware/requirements.txt
build/fez-env/bin/python hardware/verify.py hardware/actual/hardware.json
build/fez-env/bin/python hardware/verify.py hardware/results/offline.json
build/fez-env/bin/python hardware/check_ibm_layout.py
~~~

The full verifier matches the input SHA-256 fingerprint, checks the original count decoder, recomputes each score using the Hellinger affinity and regenerates the paired bootstrap intervals. The layout test uses a local FakeFez snapshot. Its circuit depth of 270 is a preflight check. Both physical circuits had depth 269 and 132 CZ gates.

The first input contains hand-set counts. Its score against its own ideal circuit output measures implementation error. The other 24 inputs are independent samples of 256 three-variable observations with known laws. The benchmark times all 25 fits and scores only the 24 known populations. Raw words are packed as integers with wire zero in the low bit. See the [offline study](hardware/OFFLINE.md) for the four laws and their seeds.

To run a new **local simulation** and CPU timing trial, use `build/fez-env/bin/python hardware/benchmark.py --out build/fez-local`. Fresh IBM submissions require an explicit live option and consume quota. The [hardware instructions](hardware/README.md) separate those submissions from verification of the archived results.

The portable archive contains the same hardware records, scripts, independent verifier and required encoding files as the checkout. Run `python3 -I tools/package_hardware.py` from the repository root to rebuild it. Inside the extracted `IBM_Fez_Droplet` directory, `sha256sum --check --quiet SHA256SUMS` verifies the packaged files.

## 7. Build the paper

The LaTeX source includes all three figures and nine tables. A TeX Live installation with pdfLaTeX, Palatino, TeX Gyre Heros, Latin Modern, AMS math, TikZ, booktabs, tabularx, fancyhdr, microtype, geometry and hyperref suffices.

~~~sh
mkdir -p build
pdflatex -halt-on-error -interaction=nonstopmode -output-directory=build paper/progress.tex
pdflatex -halt-on-error -interaction=nonstopmode -output-directory=build paper/progress.tex
~~~

The result is `build/progress.pdf`. Timestamps, fonts and TeX versions can change the PDF bytes. The source links to the project on GitHub. Use a commit permalink when citing a particular archived version.
