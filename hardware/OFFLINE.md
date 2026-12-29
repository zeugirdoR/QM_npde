# Seven-qubit Droplet pilot on the local simulator

These [measurements](results/offline.json) come from one CPU and the ideal local Qiskit Aer simulator. The [subsequent physical experiment](README.md) used the same observations and mask seed.

## What the pilot measures

The fixed [QM_npde seven-qubit example](https://github.com/zeugirdoR/QM_npde/tree/a71fff7beaf4e8913995669f62760ab45d96e45c/encoding) specifies an input table and circuit. Its hand-set counts do not establish a population density. We use it as an implementation check. Its distance to the corresponding ideal decoded output is 0.00485 for coherent Aer and 0.00379 for dephased Aer.

We also generated six independent 256-row samples for each of four piecewise-constant densities on the unit cube. Each density is constant inside each of eight octants. The first coordinate gives the low address bit. For cell masses p and q, the unsquared Hellinger distance is ‖√p − √q‖₂ / √2. The volumes cancel exactly. The means below use only the 24 samples with known population densities. Each batch time covers all 25 fits, including the archived check.

| Estimator | Mean H ↓ | Local batch time, ms ↓ |
|---|---:|---:|
| Coherent circuit, ideal Aer, 64 shots | 0.04993 | 23.805 |
| Randomized dephasing, ideal Aer, 64 shots | 0.04921 | 386.121 |
| Classical random swaps, 64 draws | 0.04905 | 12.590 |
| Classical exact dephased means | 0.04913 | 12.989 |
| Classical exact coherent means | 0.04983 | 14.084 |
| Classical validation-selected pilot | 0.05293 | 4.704 |
| Half-count histogram | 0.05636 | 0.195 |
| Empirical histogram | 0.05765 | 0.174 |

The coherent minus dephased mean difference is +0.00072. A paired percentile bootstrap gives an exploratory 95% interval of −0.00103 to +0.00249. The coherent fit won 8 times, lost 12 and tied 4. In three ties the pilot was uniform. In a fourth, the pilot retained just the parity mode and both decoders capped its gain at one. In all four cases different measured scores gave the same density. No improvement from coherence is established. The random-swap and deterministic dephased controls also have lower observed mean H than coherent Aer and both took less local time. Their small differences are compatible with sampling variability.

### Where the differences arise

| Population | Coherent Aer | Dephased Aer | Exact dephased means | Classical pilot | Half-count histogram |
|---|---:|---:|---:|---:|---:|
| Uniform | 0.01735 | 0.01780 | 0.01896 | 0.02691 | 0.05356 |
| Independent coordinates | 0.07690 | 0.07228 | 0.07348 | 0.07314 | 0.05500 |
| Three-way parity | 0.04007 | 0.03856 | 0.03877 | 0.05084 | 0.05408 |
| Two clusters | 0.06540 | 0.06819 | 0.06531 | 0.06083 | 0.06280 |

The independent law uses probabilities (0.25, 0.55, 0.75) of falling in the upper half of each coordinate. Parity puts mass (1 + 0.65 × (−1)ᵏ)/8 on a cell with k high bits. Cluster masses in address order are (0.37, 0.04, 0.03, 0.06, 0.05, 0.08, 0.07, 0.30). Data seed 260512 and mask seed 70417 fix the inputs. No population label is used during fitting. The bootstrap resamples matched datasets within each law 10,000 times, retaining equal law weights. It describes these four laws with six fits each. It does not measure calibration drift, general high-dimensional risk or timing uncertainty.

### Encoding, interference and readout

Every fit starts from the same in-memory matrix. The hybrid encoder selects and refits a classical pilot, computes three-split Walsh agreement and phase scores and selects a mode order. The archived order is pinned for reproducibility. Fourteen feature angles prepare seven qubits. Three sweeps apply 27 pair interactions, each with RXX(0.12), RYY(0.12) and RZZ(0.74). Both arms use the same rule, measurement map and decoder. The decoder applies the frozen budget projection to the seven measured Z averages and reconstructs eight normalized cell masses. Multiply masses by eight for density heights. No observation is sent as a raw row to IBM, though the angles can reveal information about the sample.

The coherent arm fixes all mask angles to zero. The dephased arm independently draws a zero or π rotation for each wire before each of nine layers, with a fresh trajectory for every shot. Both arms retain every seven-bit word. This implements randomized dephasing on average. It leaves the common fitted parameters unchanged. With ideal gates, independent Z masks remove off-diagonal terms on average at each layer. In the single-excitation subspace the exchange has swap probability sin²(0.12). Consequently the full dephased terminal word distribution can also be sampled by drawing the initial bits independently with probabilities (1 − zᵢ)/2 and swapping the two bits on each edge with that probability of exchange. The classical random-swap control uses this identity. Its random stream differs from Aer's.

One can instead apply each pair's stochastic mixing matrix directly to the means. Decoding exact means removes shot noise before nonlinear clipping and squaring. It need not equal the mean of finite-shot decoded densities. The coherent CPU reference uses 128 complex amplitudes and no measurement sampling. All exact references include classical feature construction and final decoding.

### Timing and verification

Batch timing starts with in-memory observations and stops when every density is decoded. Data generation, interpreter startup, imports, test scoring, offline checks and writing the final report are excluded. The CPU times are medians of 11 warm runs in shuffled method order. Aer uses the median of five warm runs with identical seeds, counting one set of outcomes for inference. Native worker counts are set to one. The simulator uses the logical gate set and incurs no IBM compilation, queue or network latency.

| Local timing stage, ms | Coherent Aer | Dephased Aer |
|---|---:|---:|
| Pilot, feature encoding and masks | 9.211 | 9.180 |
| Logical circuit and bindings | 0.923 | 1.206 |
| Local submission and result retrieval | 8.738 | 370.822 |
| Unpack shots and decode densities | 4.932 | 4.913 |

The simulator prepares one binding per coherent dataset and 64 bindings per dephased dataset. The large difference in Aer time is specific to this implementation. It cannot predict a physical device's latency or prove a computational advantage.

The independent CPU means and logical QASM checks agreed within 1.6 × 10⁻¹⁴. A local FakeFez snapshot compiled to 132 native two-qubit operations at total depth 270 with seed 14. The compiler removed a final phase on an idle wire whose Z measurement is unchanged, leaving 76 parameters. Three exact routed probability checks, including two masked inputs, agreed within 1.3 × 10⁻¹⁵. Both full parameter sweeps passed IBM Runtime's local preparation step. A two-input local FakeFez execution also returned 64 complete words for each arm and input. These checks establish compatibility with that offline target only.

## Reproduce locally

Use Python 3.12 from the directory containing this file. Versions are pinned in requirements.txt. The default run is offline.

~~~sh
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python verify.py
.venv/bin/python check_ibm_layout.py
.venv/bin/python benchmark.py --out build/repeat
~~~

The verify.py script independently checks every decoded shot batch, propagates all 128 dephased word probabilities, recomputes H from the affinity, and checks the bootstrap summaries. The supplied results/offline.json stores the generating masses, dataset fingerprint, all shot words as integers with wire 0 in the least significant bit, fitted masses, individual H values, timing repetitions, mean excitation checks and paired summaries. The simulator's raw outputs can be rescored without any IBM account.
