# Squared complex kernels near a mixture of Gaussians

Checks and simulation for [the note](../../studies/squared_kernel_mixtures.pdf).

~~~sh
python3 limits.py        # limiting risks near a mixture, by quadrature (NumPy, SciPy)
python3 first_order.py   # the squared kernel against ordinary corrected fits, one component
python3 bound.py         # the finite-sample bound on 60 random mixtures
g++ -O3 -march=native -ffast-math -fopenmp -o simulate simulate.cpp
for d in two4:0 two4:.3 two3:.5 uneq:.6 three:.5 mir4:.5 t4:8 one:.3; do ./simulate $d 5 300 200 500; done
~~~

`results/checks.txt` holds the output of the second and third scripts. The simulation prints the sample size times the mean squared Hellinger distance, with standard errors. The last columns are paired differences from the labelled squared kernel. "Oracle h" means the best fixed bandwidth in hindsight. The densities are defined in `density()` in `simulate.cpp`. The number after the colon is the skewness of each component, or the degrees of freedom for `t4`.
