# Magnifying the misfit of a fitted density

Suppose the data come from a quantum circuit `U` that prepares `|√f⟩`, and a circuit `V` prepares the fitted `|√f₀⟩`. One round of two reflections, one about each state, turns the angle `θ` between them into `3θ`, and `(m-1)/2` rounds turn it into `mθ`. This costs `m` uses of `U` or its inverse. Then undo the fit, apply a Hadamard to every qubit, measure, refit and repeat with the new fit. The better the fit, the larger `m` can be.

This needs a source that is itself a coherent circuit. It gives nothing for ordinary records of data, where no quantum circuit can improve the accuracy. The growth of the gain with accuracy is known: see van Apeldoorn, Cornelissen, Gilyén and Nannicini, [arXiv:2207.08800](https://arxiv.org/abs/2207.08800). We did not find this refit-and-magnify procedure in a short search, so it may be known.

~~~sh
python3 stage.py 32 12      # error against uses of the source, three densities on 64 grid points (about 5 minutes)
python3 fair.py             # the same against the theoretical best of ordinary sampling
python3 limit.py            # ideal cost to reach a given accuracy
python3 alarm.py            # copies needed to tell whether the fit is right
python3 circ.py             # the three-qubit circuit against the formula
python3 noisy.py FakeKingston 1,3,5   # the same circuit with the noise model of an IBM chip
python3 hardware.py         # the hardware test, simulated; the plan and the options are at the top of the file
python3 hardware.py --report   # scores of the saved counts, NumPy only
python3 diagnose.py         # where the hardware error came from, NumPy only
python3 hardware2.py --report  # second attempt: scores of the saved counts, NumPy only
python3 diagnose2.py        # second attempt: how solid the result is
python3 selfcal.py test 1 25 1   # calibration without switching the misfit off, simulated
~~~

The first four need NumPy and SciPy. The others need Qiskit 2.6.3, qiskit-aer 0.18.4 and qiskit-ibm-runtime 0.53.0.

## Simulations without noise

`results/fair.txt` compares the squared Hellinger error with the best that ordinary sampling can do in the same kind of model. The magnifier's error is 1.5 to 2.5 times lower at 3,000 uses of the source, 5 to 7 times at 30,000 and 12 to 30 times at 100,000. The polynomial degree is the best one in hindsight for both.

`results/alarm.txt` is about a simpler question, whether the fit is right at all. Undo the fit and look for runs that do not return to zero. For a misfit spread over all `2^q` outcomes this needs 17 times fewer copies than ordinary samples at 10 qubits and 31 times fewer at 12. A background error of 10% removes the gain below 12 qubits.

## Hardware test

The plan and the criteria are at the top of `hardware.py`. They were committed before the run.

**Result: the main criterion was not met.** Job `dcqhmj60csbc73fi9s1g` on ibm_kingston, 30 December 2026, 66 seconds, 30,000 uses of the source per repeat:

| Criterion | Result | |
|---|---|---|
| 1. Mean squared error at `m = 3` below 5.83e-5, with a 95% margin | 7.09e-5, upper bound 8.93e-5 | not met |
| 2. Below plain sampling at its best | 7.09e-5 against 5.70e-5 | not met |
| 3. The misfit is magnified 2.5 to 3.5 times | 3.05 times | met |

So the circuit does magnify the misfit by the expected factor, but on this chip the estimate was not better than separate copies allow.

`diagnose.py` was written after the run and does not change the verdict. At `m = 3` the shots explain about 3.1e-5 of the error and the calibration about 1.0e-5. The rest, about 2.6e-5, is a systematic error that the calibration did not remove (chance 0.005 if it were noise). Only 84% of the runs were clean, against 95% expected from the error rates that the chip reports. Criterion 2 says little: plain sampling had only two repeats, and its score of 5.70e-5 is well below the 1.3e-4 that its own noise predicts.

## Second attempt

The plan, the criteria and the rule for stopping early are at the top of `hardware2.py`, committed before any job. The gates are randomized so that consistent errors average out, a scouting job chooses the qubits, and there are more repeats. `rehearse2.py` is the rehearsal.

**Result: all three criteria were met.** Scouting job `dcqhsa60csbc73fia1i0` (11 seconds) and main job `dcqhsm7qvvas73aq15n0` (156 seconds) on ibm_kingston, 30 December 2026, 30,000 uses of the source per repeat:

| Criterion | First attempt | Second attempt | |
|---|---|---|---|
| 1. Mean squared error at `m = 3` below 5.83e-5, with a 95% margin | 7.09e-5, upper bound 8.93e-5 | 4.49e-5, upper bound 5.53e-5 | met |
| 2. Below plain sampling at its best | 7.09e-5 against 5.70e-5 | 4.49e-5 against 6.46e-5 | met |
| 3. The misfit is magnified 2.5 to 3.5 times | 3.05 times | 2.90 times | met |

So on this chip the circuit measured a small known misfit with 23% less squared error than the limit for unbiased estimates from the same number of separate copies.

What limits this result (`diagnose2.py`, written after the run):

- It is the second of two attempts. The chance of a mean score this low, if the true one were at the limit, is 0.019, or 0.038 after doubling it for two attempts.
- The 95% margin covers the scatter between repeats. All repeats share one calibration, and the margin does not cover its noise. With that included, about 66% of new attempts on the same chip state would meet criterion 1.
- The gain needs the calibration. Without any, the error at `m = 3` is 2.0e-4, far above the limit. With only the fraction of clean runs it is 3.4e-5. The calibration runs do not use the source and are not counted in the 30,000. They need the same compiled circuit with the misfit switched off, which an unknown source may not offer.
- The advantage over plain sampling is 1.4 times against the best of its three analyses (one-sided chance 0.09) and 2.0 times against the same analysis (0.015).
- A systematic error of about 1.6e-5 remains, more than in the rehearsal. The calibration frequencies at `m = 3` drifted slightly during the job (chance 0.012).
- The source is a small circuit of our own, with a known answer. This is not a gain for ordinary data.

## A calibration that leaves the source alone

The test above needed a version of the source with its misfit switched off. `selfcal.py` replaces it, so far only in simulation.

1. Randomize the gates. This makes the fake misfit that the chip adds small. On Kingston it fell from about 4.4e-5 to about 3e-6 in squared error.
2. What remains is one unknown number, the contrast `F`. In a tenth of the runs leave out the last Hadamards. The share of `000` is then `P0 = F cos²(3θ) + (1-F)/8`.
3. Solve this together with the ordinary runs for `F` and the misfit. Every use of the source is counted, and every repeat has its own calibration.

Use it while `mθ` is below about 0.35, which is `θ < 0.12` at `m = 3`. The bare runs show when the limit is passed.

`results/selfcal.txt` has tests on 200 random sources and chips, each at three sizes of the misfit. Below `θ = 0.12` the error was under the limit for separate copies in 99.6% of the 562 cases. Running the source forwards and then backwards gives `F` about as well. Subtracting the offset seen when the fit is compared with itself makes the result worse.

## Blind test of this calibration

The plan, the criteria and the rule for stopping early are at the top of `hardware3.py`, committed before any job. It measures 24 random sources once each. Their true misfits are sealed in a file outside the repository, whose fingerprint is in `results/hardware3.json`, and they are opened only after the estimates are saved.
