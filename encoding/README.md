# From multivariate observations to a Droplet circuit

[Progress report 03, pages 7–9](../paper/progress.pdf) · [Reproduction commands](../REPRODUCING.md) · [Original 24-file kit](QM_npde_encoding.zip)

The repository adds the [saved synthetic state](demo_state.json), [input cross-checks](input_path_checks.txt), [loader checks](loader_checks.txt), a [repeat timing](input_audit_repeat.txt) and [package versions](requirements-models.txt) to the original download. Run the examples below from this directory. The reproduction guide gives equivalent commands from the repository root.

This offline kit accompanies [QM_npde at commit fd5dc9b](https://github.com/zeugirdoR/QM_npde/tree/fd5dc9b1ddde8e488341cebe3e038ac653152d21). It adds a CSV front end, a count decoder, an alternative empirical state loader and local compilation tests. It never connects to a quantum service. All observations and counts in the examples are synthetic. The [IBM Fez study](../hardware/) uses this encoder and records the separate physical results.

## 1. Encode a sample, then decode the returned counts

Use Python 3.12 with NumPy and SciPy. The example was tested with NumPy 1.26.4 and SciPy 1.12.0 as well as NumPy 2.6.0 and SciPy 1.18.1. Run from the unpacked folder.

~~~sh
python3 hybrid.py encode demo.csv --bits 1 --modes demo_modes.json --output demo-run
python3 hybrid.py decode demo-run/state.json counts.json
~~~

The first command starts with 256 three-variable observations. It writes OpenQASM 2 to demo-run/circuit.qasm and keeps the decoder data locally in demo-run/state.json. It needs no compiler, C++ extension, hardware account or quantum SDK. The provided seven.qasm is the reference program. The second command uses the archived 64 simulated shots. The eight output masses should agree with decoded.json to numerical precision. Heights are mass times the number of equal-volume cells.

For new data, use a headerless numeric CSV, one observation per row. Choose the coordinate map into [0,1) before fitting. The density returned is in these coordinates. Transform densities back with the appropriate Jacobian if the map is invertible. The first coordinate occupies the low bits of each cell address. Data should be independent and in an order appropriate for splitting. The code uses ordered thirds for feature agreement and a separate 75/25 subdivision for choosing the pilot. Shuffle reproducibly first if rows are grouped by source. Preserve the fitted state and bit order for decoding.

~~~sh
python3 hybrid.py encode my_four_variables.csv --bits 3 --output my-run
python3 hybrid.py decode my-run/state.json my_counts.json
~~~

Use at least 16 rows, two or more columns, at least one bit per column and at most 16 total address bits. The original calibrated rule nearest the input sample size on a log scale is used. It was developed on synthetic families. Its tuning may be unsuitable for other populations. The controller chooses up to 15 nonconstant Walsh modes. Each receives an initial rotation and a phase, with zero rotations possibly omitted. The remaining scores stay classical. The three_sample folder contains source files and the policy from the original study bundle. This wrapper implements its budget projection with NumPy.

The optional --modes list fixes the Walsh address for each wire. Use demo_modes.json only to reproduce the archived demo. Floating-point ties among coefficients near zero can change the order on different software versions. For ordinary runs omit this flag, then always decode with the saved state from that run. Keep state.json local. Both angles and state can disclose information about the sample.

For an actual processor, compile circuit.qasm for the selected target and run terminal measurements. Save all counts as a JSON object with binary keys in classical register order from high index to zero, as shown by counts.json. Wire zero is at the right. Use counts from the corresponding circuit only. No postselection is required. The wrapper has no job-submission functionality.

## 2. Alternative state loader

~~~sh
python3 load_histogram.py --check -o empirical.qasm
python3 load_histogram.py demo.csv --bits 1 --check -o empirical_small.qasm
~~~

The first command tests three 4,096-cell synthetic histograms and writes the 65,536-row case, also supplied as demo12.qasm. The second command uses the included three-dimensional CSV. This alternative prepares the empirical square root. It does not smooth the density, preserve the original row order or provide coherent row queries. It is separate from the hybrid estimator. Its dense compilation uses O(M log M) classical work after binning and M−1 Ry gates plus M−2 CX gates per preparation. The explicit statevector check costs quadratic time in M and accepts up to 12 address bits. Export without --check accepts up to 20 bits.

At each binary prefix with child counts L and R, rotate by 2 atan2(sqrt(R), sqrt(L)). The rotation divides the parent probability in proportion to its child counts. Recursion yields square-root amplitudes. Gray-code multiplexing implements each level of controlled rotations. See [Möttönen et al.](https://arxiv.org/abs/quant-ph/0407010) for the general method.

## 3. Inspect resource measurements

- input_audit.txt records median classical feature, QASM and cached decoding times for 10 archived examples at each sample size. The audit uses a warmup and five repetitions per dataset on one CPU thread. It excludes disk I/O, offline selection, transpilation, network, QPU time and density queries. These times use the original compiled budget projection. The standalone CSV wrapper uses a NumPy implementation. The separate audit uses the full original study. Extract studies/three_sample.zip from the repository, install its requirements and run bash build.sh inside that extracted directory. Then run python3 input_audit.py /path/to/extracted/three_sample.
- compiled.csv is a mapping study using Qiskit 2.6.3 and qiskit-ibm-runtime 0.53.0. With a local checkout of the repository, run python3 compile_cost.py /path/to/QM_npde. The table counts native two-qubit operations and depths after level-3 transpilation over three seeds. Each instruction and its physical wires were checked against the offline target. Counts can vary across compiler versions. The demo12 case prepares an unsmoothed state. The threefold and chain cases already include the feature rotations, exchange gates and terminal readout.
- noise.txt is an illustrative simulation on one input. Run python3 noise_check.py /path/to/QM_npde with qiskit-aer 0.18.4 and the above packages. The code uses the archived logical seven-qubit program, seed 14 for mapping, two offline IBM noise models and 262,144 simulated outcomes per model to estimate the measurement laws. It resamples each law 600 times per shot budget and compares the decoded density to the exact noiseless decoded density, never to the unknown population. The reported Monte Carlo standard errors describe the resampling only. Hardware drift, time-dependent noise and job latency are outside this check.

[IBM snapshot models](https://quantum.cloud.ibm.com/docs/en/api/qiskit-ibm-runtime/fake-provider) are offline historical approximations. [Sampler examples](https://quantum.cloud.ibm.com/docs/en/guides/sampler-examples) document running circuits with parameter values. All processing stays local. The results establish no hardware speedup.
