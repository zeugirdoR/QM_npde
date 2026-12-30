# Magnifying the misfit of a fitted density

Code, counts and results for [the note](../../studies/misfit_magnifier.pdf), which gives the short version.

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
python3 hardware3.py --report  # blind test: scores of the saved counts, NumPy only
python3 diagnose3.py        # blind test: how solid the result is
python3 hardware4.py --report  # second blind test: scores of the saved counts, NumPy only
python3 diagnose4.py        # second blind test: how solid the result is
python3 informed.py saved   # both blind tests when both sides know the family of the sources, NumPy only
python3 figure.py           # the figure of the note, NumPy and Matplotlib only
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

The test above needed a version of the source with its misfit switched off. `selfcal.py` replaces it. This section is about simulations. The hardware test is in the next one.

1. Randomize the gates. This makes the fake misfit that the chip adds small. On Kingston it fell from about 4.4e-5 to about 3e-6 in squared error.
2. What remains is one unknown number, the contrast `F`. In a tenth of the runs leave out the last Hadamards. The share of `000` is then `P0 = F cos²(3θ) + (1-F)/8`.
3. Solve this together with the ordinary runs for `F` and the misfit. Every use of the source is counted, and every repeat has its own calibration.

Use it while `mθ` is below about 0.35, which is `θ < 0.12` at `m = 3`. The bare runs show when the limit is passed.

`results/selfcal.txt` has tests on 200 random sources and chips, each at three sizes of the misfit. Below `θ = 0.12` the error was under the limit for separate copies in 99.6% of the 562 cases. Running the source forwards and then backwards gives `F` about as well. Subtracting the offset seen when the fit is compared with itself makes the result worse.

## Blind test of this calibration

The plan, the criteria and the rule for stopping early are at the top of `hardware3.py`, committed before any job. It measures 24 random sources once each. Their true misfits are sealed in a file outside the repository, whose fingerprint is in `results/hardware3.json`, and they are opened only after the estimates are saved.

**Result: all three criteria were met.** Scouting job `dcqibgm0csbc73fiai6g` (11 seconds) and main job `dcqibqfqvvas73aq1mig` (112 seconds) on ibm_kingston, 30 December 2026. Every source got 30,000 uses, calibration included:

| Criterion | Result | |
|---|---|---|
| 1. Mean squared error over the 24 sources below 5.83e-5, with a 95% margin | 4.32e-5, upper bound 5.22e-5 | met |
| 2. On the first 4 sources, below plain sampling at its best | 4.85e-5 against 1.00e-4 | met |
| 3. Slope of the estimates on the truth within 0.95 to 1.05 | 1.013 | met |

So the squared error was 26% below the limit for unbiased estimates from separate copies, on sources nobody had seen, without switching the misfit off. Without the calibration the error is 1.04e-4 and the slope 0.876.

What limits this result (`diagnose3.py`, written after the run):

- The chance of a mean score this low, if the true one were at the limit, is 0.004. 19 of the 24 sources are below the limit one by one.
- About 1.4e-5 of the error is systematic, and about 9e-6 of that is the same for every source. It sits mostly in one of the seven directions. The calibration does not remove it, and more runs would not either.
- Criterion 2 rests on four sources. The chance of such a difference by luck is 0.12. Plain sampling scored worse than its own noise predicts, 5.8e-5. Against that figure the gain is 1.34 times.
- This is the third hardware test of the magnifier. The first one failed. This is the first test of this calibration.
- The sources are small circuits of one family that we can run backwards. This is not a gain for ordinary data.

## Removing the error that is the same for every source

The blind test left a constant shift, mostly in the direction of the middle qubit. A constant shift looks exactly like a misfit, so one circuit cannot tell them apart. None of the gate errors tried in simulation explains its size. `balanced.py` removes it in simulation, without a reference source and without extra uses:

1. Swap. In half of the runs the source and the fit exchange roles. The misfit changes sign and most of the shift does not, so half the difference of the two estimates keeps only the misfit. This adds an error of second order in the misfit, 6e-7 on average for these sources.
2. Sets. The runs are shared among four separate sets of three qubits, whose shifts differ.

Together they lower the systematic error from 7.8e-6 to 1.7e-6 at about the contrast seen on Kingston (`results/balanced.txt`).

## Second blind test

The plan, the criteria and the rule for stopping early are at the top of `hardware4.py`, committed before any job. It measures 24 new sealed sources with the swap, on four sets of qubits side by side, and asks whether the shared shift is gone.

**Result: all three criteria were met.** Scouting job `dcqipivqvvas73aq26l0` (4 seconds) and main job `dcqipqgq40ec73fu8mlg` (20 seconds) on ibm_kingston, 30 December 2026. Every source got 30,000 uses, calibration included:

| Criterion | First blind test | Second blind test | |
|---|---|---|---|
| 1. Mean squared error below 5.83e-5, with a 95% margin | 4.32e-5, upper bound 5.22e-5 | 3.01e-5, upper bound 3.58e-5 | met |
| 2. Squared size of the shared shift below 4.5e-6 | 9.3e-6 | -1.1e-6 (zero within the noise) | met |
| 3. Slope of the estimates on the truth within 0.95 to 1.05 | 1.013 | 1.003 | met |

The squared error was 48% below the limit for unbiased estimates from separate copies, and 23 of the 24 sources were below it one by one. The finite number of runs alone accounts for 2.96e-5, so no systematic error is visible (4.8e-7 with an uncertainty of 3.4e-6).

What limits this result (`diagnose4.py`, written after the run):

- It does not show which change removed the shift. On single sets the ordinary circuit had a shared shift of 3.3e-6 with an uncertainty of 2.6e-6, less than in the first blind test. The set used there showed no clear shift this time, with a newly compiled circuit. The cause of that shift is still unknown.
- This is the fourth hardware test of the magnifier. The first one failed and the last three met their criteria.
- The sources are three-qubit circuits of one family that we can run backwards, with small misfits. This is not a gain for ordinary data.

## If both sides know the family

The limit 5.83e-5 counts seven free amplitudes, but the sources of the blind tests have only five free numbers, drawn in a known way. Somebody who is told this can do better with separate copies. `informed.py`, written after the tests, tells both sides. Squared errors, with 95% upper bounds in brackets:

| What is known | Separate copies, at best | First blind test | Second blind test |
|---|---|---|---|
| Nothing | 5.83e-5 | 4.32e-5 (5.22e-5) | 3.01e-5 (3.58e-5) |
| The family: five free numbers | 4.17e-5 | 3.58e-5 (4.46e-5) | 2.04e-5 (2.43e-5) |
| The family and how the sources were drawn | 3.3e-5 | 3.07e-5 (3.91e-5) | 1.80e-5 (2.15e-5) |

The second blind test stays below the limit with its margin in every row, the first one only in the first row. The magnifier's own estimate, which uses nothing, is not clearly below what a fully informed observer could reach with separate copies. The records are in `results/informed.txt`.
