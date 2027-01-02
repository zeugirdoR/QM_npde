# The 24-source development pilot

The Q2b v3 pilot preceded the [48-source replication](../K48/). The two studies used disjoint synthetic source draws on IBM Kingston on 2 January 2027. This directory contains the earlier pilot only. Its original hardware circuits used **separate first-stage visibility fits**. The idea of pooling came from examining those results afterward.

## Offline replay

Use Python 3.12 with NumPy and SciPy. Keep the sibling K48 directory in place. No IBM connection, credentials, additional checkout or device calls are needed. From this directory run

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python replay_pilot.py
python comparator.py ledger.json --verify-module ../K48/adaptive_magnifier.py > redraw.json
```

The first command verifies the source commitment, count totals and grouped circuit manifest, refits the first stage, reconstructs the actual second stage, regenerates the frozen ideal comparator and checks a separate probability-table implementation of pooling. Run with assertions enabled. The second command repeats the optional 100,000-suite comparator sensitivity analysis. Its JSON output contains the seed, numerical checks, per-source diagnostics and Monte Carlo standard errors.

The reference log [replay_pilot.txt](replay_pilot.txt) used NumPy 2.6.0 and SciPy 1.18.1. The archived [sensitivity.json](sensitivity.json) used NumPy 1.26.4 and SciPy 1.12.0. Both environments passed the pilot replay. Numerical optimizers and multinomial random streams can vary with version. With NumPy 2.6.0 the same Monte Carlo command gave 99.586% lower hardware mean infidelity and a 27.717% threshold rate. The NumPy 1.26.4 environment reproduced the archived JSON byte for byte. Replaying the actual second stage always uses the saved, individual initial angles that determined the physical gates.

## Experimental design

The suite comprised eight sources per graph, shuffled before the run. Each circuit prepared a positive real state with three single-qubit rotations and either no interaction, a signed interaction on 0–1, or one on 1–2. Each rotation had a cosine-squared prior of half-width 0.20 rad around 1.50, 1.57 or 1.50 rad. The nonzero coupling magnitude had the same prior form with center 0.22 rad and half-width 0.08 rad. The sign was equiprobable. The source template retained both candidate edge slots. The estimator received counts and fitted quantities. The true graph labels and preparation parameters were reserved for source preparation and scoring.

A public echo on six three-qubit lines selected four lines with mean return probability 0.8765, above the 0.85 continuation threshold. Each source supplied 3,000 direct pilot measurements. BIC selected a graph with fitted scalar visibility in [0.70, 1]. The balanced three-call refinement used 4,000 flat and 500 bare measurements per sign. This totals 3,000 + 3 × 9,000 = 30,000 source or inverse-source calls per source, or 720,000 scored calls. The scout was additional. The device charged 30 QPU seconds across the three jobs. All 24 sources were retained.

The predeclared paired comparison used **projected state infidelity** against a single ideal 30,000-shot computational-basis BIC draw per source, with seed 2027010299. Ties counted as non-wins. At least 17 of 24 wins met the stated threshold. The observed 18 wins give a one-sided binomial tail of 0.011328 under fair independent signs, also an upper bound when the conditional probability of each win given earlier outcomes is at most one half. Shared device drift can threaten those assumptions. The test concerns a specific comparator and win probability. It does not test superiority in mean loss over all possible measurements.

## What changed before K48

Mean Hellinger distance was computed retrospectively as the average of the individual distances ‖√p − √q‖₂/√2. Infidelity is 1 − |⟨ψ, ψ̂⟩|². The final hardware and ideal comparator estimates in this replay have positive amplitudes. The two metrics thus rank each pair identically.

| Estimator | Mean Hellinger distance | Mean infidelity |
|---|---:|---:|
| Individual first-stage hardware fit | 0.033345 | 0.00386111 |
| Pooled first stage, retrospective | 0.017585 | 0.00071032 |
| Hardware refinement before projection | 0.003915 | 0.00003209 |
| Hardware refinement after projection | 0.002998 | 0.00001974 |
| Ideal separate-copy BIC | 0.003673 | 0.00002916 |

The initial, final and comparator graph fits each matched all 24 true graphs. The projected hardware estimate had 18.4% lower mean Hellinger distance than the frozen comparator. In a separate sensitivity analysis, holding hardware results and sources fixed and redrawing only the ideal counts, the hardware mean infidelity was lower in 99,615 of 100,000 suites. The 17-win threshold held in 27,848 suites. This Monte Carlo exercise measures sensitivity to comparator noise. It supplies no new hardware replications. It uses a positive analytic MLE for each graph, with the original BIC penalty. The analytic fit reproduced all 24 frozen pairwise decisions.

Fifteen individual visibility fits hit a boundary. For item i the exploratory correction retained the selected graph and used the average visibility of the other 23 fits. It removed the implied uniform component from the pilot frequencies and then fit the corresponding marginals. All corrected cells were positive. Pooling improved 13 of 24 pilot estimates and reduced the largest initial angle from 0.12067 to 0.04942 rad. A new initial fit changes the second-stage circuit. The stored second-stage counts cannot establish the resulting final accuracy. K48 tested the revised procedure on fresh sources.

## Data provenance

- [frozen.json](frozen.json) is the original parameter and commitment record from observer_genesis revision `1f715ef87cf5a84580ba4c1fbdac23c2149ce302`. The recorded commit time was 73.5 seconds before scout creation. The design summary above was written retrospectively. The [original preregistration](https://github.com/zeugirdoR/observer_genesis/blob/1f715ef87cf5a84580ba4c1fbdac23c2149ce302/PHASE12B_Q2B_PREREGISTRATION.md) is the historical text.
- [ledger.json](ledger.json) is the original `experiments/phase12b_q2b_kingston.json` at revision `15e4fec9c4a7bbf5b26844f7161dee9109c06183`. It contains job identifiers, timings, per-line count aggregates, the fitted estimates, and the disclosed source parameters and random salt. The seal verifies consistency of the disclosed values with the earlier record. It cannot prove who viewed the file.
- The two revisions have identical estimator code. Its SHA-256 matches [the module shipped with K48](../K48/adaptive_magnifier.py). [fit.py](../K48/fit.py) implements the pooled rule and the original balanced second-stage decoder. The pilot audit does not require a live job or access to the separate repository.
