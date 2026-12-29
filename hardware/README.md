# First seven-qubit Droplet experiment on IBM Fez

[Two-page experiment note](IBM_Fez_Droplet_results.pdf) · [Hardware and CPU measurements](actual/hardware.json) · [Verification record](actual/ibm_verification.json) · [Offline pilot](OFFLINE.md)

On 29 December 2026, two IBM Quantum Open Plan jobs ran the same seven-qubit density estimator on `ibm_fez`. We kept all 3,200 terminal measurements. A second retrieval by ID returned the same words in the same order. The CPU random-swap estimator had lower mean Hellinger distance and shorter elapsed time than either physical job.

| Run | IBM job ID | Bindings × shots | Mean H | Time for 25 fits |
|---|---|---:|---:|---:|
| [Coherent](actual/coherent.json) | `dcph7r4f4m3s73cn7sm0` | 25 × 64 | 0.054903 | 10.079 s |
| [Dephased](actual/dephased.json) | `dcph7tsf4m3s73cn7sog` | 1,600 × 1 | 0.053399 | 12.337 s |
| CPU random swaps | No device | 64 draws per fit | 0.049052 | 12.783 ms |
| CPU exact coherent means | No device | 128 amplitudes per fit | 0.049834 | 14.346 ms |

## What was measured

Every method received the same 25 matrices of 256 rows and three variables. Each returned eight normalized cell masses. The first input is a fixed example with no known population law. It counts toward elapsed time and circuit diagnostics only. The remaining 24 are six independent samples each from uniform, independent-coordinate, three-way parity and two-cluster distributions. The [offline protocol](OFFLINE.md) gives the cell masses and seeds. Each density is piecewise constant on the eight octants of the unit cube. The unsquared population Hellinger distance equals the Euclidean distance between square-root mass vectors divided by √2.

The [controller](benchmark.py) computed the pilot, split-sample agreements and phase angles from each input. Both quantum jobs used the same parameters, physical mapping, 27 pair interactions, 132 native CZ gates and depth 269. The coherent job kept the random mask angles at zero. The other job drew independent zero or π phase rotations on every wire before each of nine layers, with new masks on each shot. Dephasing holds in the ensemble. Neither method used outcome filtering or feedback.

The [CPU random-swap algorithm](benchmark.py) samples the complete ideal dephased word distribution from independent initial bits followed by stochastic exchanges, with swap probability sin²(0.12). The [exact CPU controls](independent.py) propagate 128 coherent amplitudes or seven dephased means, then apply the same nonlinear decoder. The [full results](actual/hardware.json) include these controls, the classical pilot, a half-count histogram and the empirical histogram.

The difference in mean H for coherent minus dephased hardware was +0.00150, with an exploratory paired 95% interval of −0.00104 to +0.00391. Against CPU random swaps the difference was +0.00585, with an interval of +0.00337 to +0.00840. Positive differences favor the comparator. We resampled paired datasets 10,000 times within the four laws. These intervals describe sampling across the tested data and exclude calibration drift, queue variation and multiple-comparison adjustments.

## Reading the records

- [hardware.json](actual/hardware.json) stores the sample fingerprint, generating masses, scores and run metadata. For each IBM method, `words[i]` contains 64 seven-bit integers for input `i`. Logical wire 0 is the least significant bit. The first H entry is null. The first decoded estimate is compared separately with its own noiseless reference.
- [coherent.json](actual/coherent.json) and [dephased.json](actual/dephased.json) are the original per-job records before population scoring. The `preflight` field in the combined file is an offline FakeFez compilation, with depth 270. Find each physical mapping under `methods` in the corresponding `circuit` field.
- Each hardware batch starts with the observations in memory and ends with the decoded masses. This includes feature computation, routing, checking and binding, submission, waiting, measurement download and decoding. The two jobs spanned 23.394 s including the 0.978 s gap. One shared connection and discovery step added 6.348 s. IBM recorded 3 and 4 chargeable QPU seconds within that time. File export, data generation and truth scoring were outside the timers. CPU timings are medians of 11 warm batches in shuffled order.
- [Earlier Aer benchmark](results/offline.json) and [separate CPU timing repeat](results/cpu_recheck.json) use the same inputs. The times in the main comparison come from the CPU runs archived with the physical measurements. We ran one IBM job per method, coherent first. This experiment establishes no general runtime ratio or high-dimensional advantage.

## Check the experiment without a cloud account

From the repository root or the top of the extracted experiment package, run the standard-library check with Python 3.10 or later.

~~~sh
python3 -I tools/verify_hardware.py
~~~

This independently decodes every measured word using the archived CPU pilots and checks both job records. For a second check with the original encoder, input generation, probability propagation and bootstrap resampling, use Python 3.12 with the pinned dependencies.

~~~sh
python3.12 -m venv build/fez-env
build/fez-env/bin/python -m pip install -r hardware/requirements.txt
build/fez-env/bin/python hardware/verify.py hardware/actual/hardware.json
build/fez-env/bin/python hardware/verify.py hardware/results/offline.json
build/fez-env/bin/python hardware/check_ibm_layout.py
~~~

The [PDF generator](make_hardware_pdf.py) reproduces the two-page experiment note using ReportLab, Lato and DejaVu fonts at the specified Linux paths. The written interpretation refers to the archived jobs. Run `python3 hardware/make_hardware_pdf.py build/fez-note.pdf` with these dependencies installed.

## Optional IBM access

The [retrieval script](verify_ibm.py) requires access to the original IBM account, a locally saved `droplet-open` profile and retained job records. It retrieves the existing jobs and writes a separate `actual/ibm_recheck.json` without resubmitting them. The original [verification record](actual/ibm_verification.json) remains unchanged. Keep API keys and Qiskit account files private.

The following command requests **two new physical jobs** and consumes Open Plan quota. Run it only for an intentional replication, with a configured profile and a fresh output directory. The [adapter](openplan.py) checks the device, plan and positive balance before submission. It has no paid fallback. Results and calibrations can change between runs.

~~~sh
build/fez-env/bin/python hardware/benchmark.py --live-open --backend ibm_fez --out build/new-fez-run
~~~

If a connection fails, check the recorded IDs and IBM workloads before attempting a fresh run. A submission can succeed even if its acknowledgement is lost.
