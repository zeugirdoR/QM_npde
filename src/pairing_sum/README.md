# The 1997 pairing sum

Code and recorded outputs for [the note](../../studies/pairing_sum.pdf). It tests the squared sum over pairings proposed in Section 3 of [Rodriguez (1997)](https://arxiv.org/abs/physics/9712041) as a density estimator, and runs it as a four-qubit circuit.

## Exact classical calculations

The C++ programs need a compiler with OpenMP and nothing else. Arguments are the number of observations, the number of repeats and the seed. Errors are 1000 times the squared Hellinger distance.

~~~sh
g++ -O3 -march=native -ffast-math -fopenmp -o pairs pairs.cpp
g++ -O3 -march=native -ffast-math -fopenmp -o averaged averaged.cpp
g++ -O3 -march=native -ffast-math -fopenmp -o loops loops.cpp
g++ -O3 -march=native -ffast-math -fopenmp -o circuit_estimator circuit_estimator.cpp
./averaged 11 800 31; ./averaged 15 300 32; ./averaged 19 90 33
./pairs 11 1500 777 1; ./pairs 15 500 778 1; ./pairs 19 160 20261229 1; ./pairs 19 130 20261229 1 3
./loops 11 600 991; ./loops 14 200 992
./circuit_estimator 0 0 0 0
./circuit_estimator 11 500 41 110; ./circuit_estimator 11 400 41 22 2; ./circuit_estimator 11 400 41 22 3; ./circuit_estimator 15 150 42 30
python3 squared_kernel.py 1 100 300; python3 squared_kernel.py 2 400 70; python3 squared_kernel.py 3 1000 16
python3 identities.py
~~~

| File | What it computes | Output |
|---|---|---|
| `averaged.cpp` | Width averaging, interfering widths, the table in the note | `results/averaged_*.txt` |
| `pairs.cpp` | One width, real and complex kernels, best setting in hindsight and from the data | `results/pairs_*.txt` |
| `loops.cpp` | The squared sum over all loops, a permanent | `results/loops.txt` |
| `circuit_estimator.cpp` | The circuit at finite angles, and how often every qubit reads 1 | `results/circuit_estimator.txt`, `results/success.txt` |
| `squared_kernel.py` | The simple squared kernel against classical estimators | `results/squared_kernel.txt` |
| `identities.py` | The propositions against direct enumeration | `results/identities.txt` |

Four recorded runs stopped at a time limit before their last density. `pairs 19 160` has three densities, and its fourth comes from the run with 130 repeats. `squared_kernel.py` with 1000 rows has three. `circuit_estimator` with 11 observations has two, and its others come from the runs with 400 repeats, which used 22 of the 110 left-out pairs. With 15 observations it has two. The last argument of `pairs` and `circuit_estimator` selects one density.

## Circuits

~~~sh
python width_register.py          # a shared width register against widths inside the angles, simulated
python hardware.py --report       # scores of the saved counts, NumPy only
python hardware.py --ideal        # simulate without noise
python hardware.py                # simulate with the noise model of ibm_fez
python figure.py                  # figure of the note
~~~

The circuits need Qiskit 2.6.3, qiskit-aer 0.18.4 and qiskit-ibm-runtime 0.53.0. `hardware.json` holds the counts of all three runs. The first two simulation commands overwrite their entries in that file. `--real` submits a job, and stops if a hardware run is already saved or the account is not on the free Open Plan.
