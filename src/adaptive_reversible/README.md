# Adaptive quantum estimation of unknown reversible sources

[Paper](../../paper/adaptive_reversible.pdf) · [LaTeX](../../paper/adaptive_reversible.tex) · [Paired plots](../../paper/adaptive_pairs.pdf) · [Four-page hardware report](K48/report.pdf) · [Frozen protocol](K48/protocol.md)

On 2 January 2027 we tested a pooled pilot fit, a three-call coherent refinement and a classical graph projection on 48 fresh three-qubit sources on `ibm_kingston`. For each source, the adaptive estimator could call the unknown preparation and its inverse. The primary classical estimators received independent ideal computational-basis observations. Both budgets were 30,000 per item, including the adaptive pilot and the bare calibration shots. The public scout is extra and included in elapsed time.

| Procedure | Mean Hellinger distance | Elapsed time for all 48 |
|---|---:|---:|
| Projected Kingston | 0.002954 | 419.330 s |
| Raw Kingston | 0.004133 | Same acquisition |
| Ideal histogram | 0.005283 | 0.240 s |
| Ideal graph BIC | 0.003733 | 0.244 s |
| Ideal Bayesian graph average | 0.003579 | 0.281 s |

The projected estimator improved on the Bayesian average for 32 of 48 sources. The combined accuracy and runtime criterion failed. The strongest evidence concerns structured estimation with access to an inverse source. The local classical timings include generating synthetic observations. The simultaneous physical direct-copy control used lower-ranked qubits and shared the adaptive jobs. It cannot provide an independent acquisition clock.

## Evidence by stage

- The [development experiment](pilot/) used 24 different sources and individual pilot fits. Pooling was an exploratory recalculation of that initial stage. Its results motivated the replication. The [earlier circuit note](https://github.com/zeugirdoR/QM_npde/blob/main/studies/misfit_magnifier.pdf) gives the project's preceding tests.
- The [replication](K48/) includes the [pre-run commitment](K48/freeze.json), [opened source parameters](K48/sealed.json), [job records and counts](K48/run.json), [second retrieval](K48/readback.json), [quantum estimates](K48/quantum.json), [ideal draws and times](K48/ideal.json), [physical direct control](K48/direct.json) and [scores for each source](K48/scores.json). Each row of `scores.json` is one source. `quantum` denotes the projected estimate.
- The original [pre-scoring hashes](K48/locked-original.json) are unchanged. The [public replay hashes](K48/locked.json) differ only for the ledger with account-wide usage snapshots removed. Synthetic sources and random salts have been intentionally disclosed for verification. See the [release notes](K48/README.md#public-release). File consistency cannot establish independent custody of the hidden source file.
- [geometry.py](geometry.py) and its [output](geometry.txt) are post-disclosure checks. They test all 288 circuit variants against matrix exponentials, isolate the deterministic bias from the exchange, and calculate the local precision model, signed error cross products and paired gains. The geometric median in [extra](K48/extra/) is a separate exploratory comparator.

## Offline checks

Use Python 3.10 or later from the repository root for the quick check. No external packages or account are required. It checks the saved public digests, job receipts, main comparisons, timing decision and the difference between the two scoring manifests. It reads the archived retrieval report and makes no independent network requests.

```sh
python3 -I src/adaptive_reversible/verify_release.py
```

For count-level replay we used Python 3.12.3, NumPy 2.6.0 and SciPy 1.18.1. For circuit checks we used Qiskit 2.6.3. The original hardware environment also had qiskit-ibm-runtime 0.53.0. The device service is unnecessary for replay. Use normal Python with assertions enabled. From the repository root run

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
cd src/adaptive_reversible
python pilot/replay_pilot.py
python geometry.py
cd K48
sha256sum --check --quiet SHA256SUMS
python replay.py
python statecheck.py
python -c "import score; result = score.calc(); print(result == score.load('scores'))"
```

The last comparison includes 20,000 stratified paired bootstrap resamples and 512 new simulated classical suites, conditional on the saved hardware estimates. It reproduced the saved JSON exactly in the reference environment. Different numerical libraries can change last digits, optimization paths or simulated draws. The count replay uses the actual fitted angles that were bound into the refinement circuit. The recorded timing is historical. None of these commands submits a job. Do not run the archived live acquisition scripts for reproduction.

## Rebuild the paper

From the repository root the optional first command regenerates Figure 2 with Matplotlib (tested with 3.11.0). The vector plot is included, so the PDF itself can be built with pdfLaTeX alone. The paper uses standard TeX Live packages including Palatino, TeX Gyre Heros, TikZ, booktabs and microtype.

```sh
python3 src/adaptive_reversible/figure.py
cd paper
pdflatex -halt-on-error adaptive_reversible.tex
pdflatex -halt-on-error adaptive_reversible.tex
```

Verify the shipped checksums before rebuilding. New PDF builds can change timestamps and file digests. The separate [K48 guide](K48/README.md) covers the original short report and the [pilot guide](pilot/README.md) describes the optional 100,000-suite development sensitivity analysis.
