# Quantum Droplets for multivariate nonparametric density estimation

[Read the progress paper](paper/progress.pdf) · [LaTeX source](paper/progress.tex) · [Study index](studies/INDEX.md) · [Reproduction guide](REPRODUCING.md)

Can a quantum circuit estimate an unknown joint density more accurately and in less time than a classical computer given the same observations?

**Our first hardware run used all 64 shots for each density estimate. Classical random swaps achieved lower mean Hellinger error in less time than either IBM job.** The separate empirical square-root estimator in section 1 is consistent at fixed dimension under grid refinement. The present hardware test used the seven-qubit hybrid estimator in section 7.

## Adaptive quantum estimation of unknown reversible sources

[Read the new paper](paper/adaptive_reversible.pdf) · [LaTeX](paper/adaptive_reversible.tex) · [Data and offline replay](src/adaptive_reversible/) · [Blinded protocol](src/adaptive_reversible/K48/protocol.md)

On 2 January 2027 a blinded replication on `ibm_kingston` tested 48 fresh three-qubit sources. The adaptive circuit and classical graph projection achieved mean Hellinger distance **0.002954**, 17.5% below Bayesian graph averaging on ideal independent observations (0.003579). The projected estimate won 32 of 48 pairs. The raw reconstruction scored 0.004133, behind both classical graph estimators.

**The joint accuracy and speed criterion failed.** Total elapsed time was 419.33 s for the remote hardware workflow and 0.281 s for the local Bayesian calculation including synthetic observation generation. Both arms had 30,000 uses per source. Only the adaptive procedure could reverse the source. This is a different experiment from estimating a density from stored observations.

## First hardware experiment on IBM Fez

On 29 December 2026, we ran two jobs on `ibm_fez`. Both used the same seven physical qubits, circuit layout, classical pilot and decoder. The coherent job kept its phases. The dephased job drew fresh random Z masks before every exchange layer on each shot. We retained all 3,200 measured words and verified them by retrieving both jobs again.

| Method | Mean Hellinger distance ↓ | Time for 25 fits ↓ |
|---|---:|---:|
| IBM coherent | 0.054903 | 10.079 s |
| IBM dephased | 0.053399 | 12.337 s |
| CPU random swaps, 64 draws | **0.049052** | 12.783 ms |
| CPU exact coherent means | 0.049834 | 14.346 ms |
| CPU empirical histogram | 0.057648 | **0.175 ms** |

We scored 24 independent samples of 256 rows from four three-dimensional densities. A 25th input without a known population law counted only toward timing and implementation checks. Lower scores are better. The mean difference for coherent minus dephased hardware was +0.00150, with a paired 95% bootstrap interval of −0.00104 to +0.00391. This small pilot leaves the effect of coherence uncertain.

Each batch starts with the observations in memory and ends with eight normalized cell masses per fit. Hardware times include encoding, routing, submission, queueing, measurement download and decoding. Shared IBM connection and discovery took 6.348 s once. Both jobs together took 29.742 s including setup and the gap between them. IBM charged 7 QPU seconds. We ran one job per method, so the observed timing ratios depend on that queue and calibration.

[Progress report 03, pp. 10–11](paper/progress.pdf#page=10) · [Hardware study and source](hardware/) · [Two-page results](hardware/IBM_Fez_Droplet_results.pdf) · [Measurements](hardware/actual/hardware.json) · [Experiment ZIP](hardware/IBM_Fez_Droplet_experiment.zip)

## The 1997 pairing sum on four qubits

The original "QM" proposal squares a sum over all ways to pair the observations and the query. It runs on one qubit per observation plus one, and giving every pair its own width needs no extra qubit. In exact calculations with up to 19 observations it did not improve density estimation: no version beat both a simple squared kernel and the averaged classical path sum of the same paper. A test on `ibm_kingston` with three observations met its three criteria, fixed in advance. Keeping only the shots in which every qubit reads 1 favours the isolated observation. Keeping every shot gives an ordinary kernel curve.

[Four-page note](studies/pairing_sum.pdf) · [Code, commands and counts](src/pairing_sum/)

## Can we load the observations on current hardware?

[Progress report 03](paper/progress.pdf), pages 7–9, examines the work between a CSV file and the final density. The hybrid controller encodes 65,536 observations as 30 angles after fitting a classical pilot. The complete empirical-root loader uses fewer logical qubits but requires much more work per shot.

| Program | Logical qubits | Mapped two-qubit gates on FakeMiami | Mapped two-qubit gates on FakeFez |
|---|---:|---:|---:|
| Small butterfly | 7 | 102–105 | 132–138 |
| Fitted butterfly | 15 | 369–387 | 561–570 |
| Empirical histogram tree | 12 | 5,850–6,330 | 8,295–9,074 |

Ranges come from three compilation seeds on archived IBM device models. The butterfly programs include the exchanges and readout. The tree prepares the empirical state before smoothing. Only the seven-qubit circuit was tested with both modeled noise and a physical processor. The 12- and 15-qubit rows report offline compilation costs.

[CSV encoder and decoder](encoding/) · [Original downloadable kit](encoding/QM_npde_encoding.zip) · [Compilation records](encoding/compiled.csv) · [Noise results](encoding/noise.txt)

## What the earlier parity simulation showed

In a synthetic density, a hidden interaction affected 4 to 10 coordinates. Every marginal missing a participating variable was uniform. Across 256 datasets with 256 observations each and interaction strength 0.8, the coherent chain recovered the interaction. Giving a classical estimator the same selected parity erased the apparent quantum advantage.

| Estimator | Mean Hellinger distance ↓ |
|---|---:|
| Dephased chain | 0.324920 |
| Coherent chain, ideal probabilities | 0.024531 |
| Matched classical parity | 0.024531 |
| Classical refit using all rows | 0.017208 |

[Read the bound and discovery tests](studies/growing_order_droplets.md). An independent implementation of the summary calculation checks the parity identity for each fit.

## Four different observation models

| What the estimator receives | What the evidence supports |
|---|---|
| [An unknown reversible preparation](paper/adaptive_reversible.pdf) | In a [blinded 48-source replication](src/adaptive_reversible/), the hybrid estimator had lower mean Hellinger error than all three specified independent-copy methods. It took longer. |
| [Stored independent observations](studies/full_root_derivation.md) | A general joint estimator. In [two-split](studies/weak_memory.md) and [three-split](studies/three_sample.md) tests, simpler classical controls obtained lower mean Hellinger error and shorter CPU times than the coherent simulations. |
| [Coherent indexed access to rows](studies/general_entangled.pdf) | A reduction in ideal query count for one fitted value on a specified family. [Loading, memory and readout](studies/droplet_memory.pdf) still cost time. |
| [A fresh physical displacement](studies/oscillator_lab.pdf) | Conditional advantages in worst-case integrated squared error per sensing budget. The [independent squeezed-probe comparison](studies/squeezed_benchmark.pdf) depends on the directions, photon budget and access to the source. |

The optical results are mathematical bounds and synthetic checks. Integrated squared error and Hellinger distance answer different questions. An optical risk reduction cannot be read as a Hellinger improvement or a computational speedup.

## Try the results locally

With Python 3.10 or later, run these commands from the repository root. All four use only the standard library. They require no IBM account.

~~~sh
python3 -I tools/verify_results.py
python3 -I tools/verify_encoding.py
python3 -I tools/verify_hardware.py
python3 -I examples/three_sample/decode.py
~~~

The first recomputes selected statistics from six archived studies. The second checks the archived encoding and hardware-model records. The third independently decodes the IBM words and checks the paired scores and timing records. The fourth decodes 64 simulated measurements into eight cell probabilities. The [seven-qubit circuit](examples/three_sample/threefold.qasm) and [count format](examples/three_sample/README.md) are included.

## Explore the archive

- [Studies](studies/INDEX.md) links the reports, supporting notes, original experiment packages, plots and OpenQASM programs. Each package preserves its own assumptions, evaluation protocol and reference outputs.
- [Source browser](src/) mirrors the code from 77 packages. Use the complete study ZIPs for execution. The standalone early scripts sit beside their reports in [studies](studies/).
- [Reproduction guide](REPRODUCING.md) maps the paper to datasets, explains the timing protocol and gives commands for rerunning selected checks.
- [Checksums](SHA256SUMS) cover the distributed files. The [third progress report](paper/progress.pdf) is a research snapshot dated 29 December 2026.

The starting question about summing paths comes from C. C. Rodriguez, [Cross Validated Non parametric Bayesianism by Markov Chain Monte Carlo](https://arxiv.org/abs/physics/9712041). The [photonic study](studies/photonic_density.pdf) distinguishes the factorized sum over independent choices from the sum over perfect matchings.
