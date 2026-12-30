# Squared complex kernels near a Gaussian

Checks, simulation and formal proof for [the note](../../studies/squared_kernel_theorem.pdf). The [Lean proof](lean/) has its own README.

~~~sh
python3 checks.py                 # formulas and inequalities of the proofs, NumPy only
g++ -O3 -march=native -ffast-math -fopenmp -o simulate simulate.cpp
./simulate 0 1 50 200 1000 4000   # skewness, seed, sample sizes
./simulate .3 2 50 100 200 400 1000
./simulate .6 3 25 50 100 200 400
~~~

`results/checks.txt` and `results/simulate.txt` hold the recorded outputs. The simulation prints the sample size times the mean squared Hellinger distance. The two kernel methods use their best fixed bandwidth in hindsight. The squared kernels use the sample variance and no tuning.
