# Reproducing the progress report

The [paper](paper/progress.pdf) synthesizes several lines of work. Each original experiment has its own source, reference outputs and assumptions. Files with identical names in different packages may implement different models. Extract each ZIP into a separate directory.

## 1. Check the records without executing the study programs

From the root of a clean checkout, use Python 3.10 or later. The summary script reads only ZIP members and uses the standard library. The optional first command checks file integrity on systems with GNU coreutils.

~~~sh
sha256sum --check --quiet SHA256SUMS
python3 -I tools/verify_results.py
~~~

A successful run ends with `All checks passed.` This verifies stored calculations and reported rounding. It cannot certify the proofs, repeat a physical experiment or benchmark the system running the script.

| Paper location | Record or calculation | Study package |
|---|---|---|
| Section 1 | Whole-root learning, sparse simulation and 35 small programs | [Full root](studies/full_root_experiment.zip) |
| Figure 1 and section 2 | Parity masks, per-fit losses and strong versus weak signals in `dg_results.json` | [Growing order](studies/growing_order_droplets.zip) |
| Section 2 | 48D directional routing, forest control and out-of-bank trials in `high.json` | [Momentum](studies/momentum_droplets.zip) |
| Table 1 | Raw test and repeat scores and timing rows in `weak_*.json` and `tri_*.json` | [Weak interaction](studies/weak_memory.zip) and [butterfly](studies/three_sample.zip) |
| Table 2 | Separate 240-dataset mode selection comparison in the butterfly follow-up | [Butterfly](studies/three_sample.zip) and [analysis](studies/three_sample.md) |
| Table 3 | Optical bounds from `reference/comparison.txt` | [Optical sensing](studies/oscillator_lab.zip) |
| Section 5 | Four-direction comparison from `reference/four.txt` | [Matched photon budgets](studies/squeezed_benchmark.zip) |
| Section 6 | Local Hessian pilot at an anisotropic peak | [Hessian](studies/hessian_droplets.zip) |

The summary script checks Figure 1, the directional experiment, Table 1 and the reductions in section 5. For the remaining results use the linked derivations and study-specific scripts. The [original square-root rotation package](studies/root_circuit.zip) studies a different finite model from the consistent construction in section 1.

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

## 5. Build the paper

The LaTeX source includes the chart and tables. A TeX Live installation with pdfLaTeX, Palatino, TeX Gyre Heros, Latin Modern, AMS math, TikZ, booktabs, tabularx, fancyhdr, microtype, geometry and hyperref suffices.

~~~sh
mkdir -p build
pdflatex -halt-on-error -interaction=nonstopmode -output-directory=build paper/progress.tex
pdflatex -halt-on-error -interaction=nonstopmode -output-directory=build paper/progress.tex
~~~

The result is `build/progress.pdf`. Timestamps, fonts and TeX versions can change the PDF bytes. The source links to the project on GitHub. Use a commit permalink when citing a particular archived version.
