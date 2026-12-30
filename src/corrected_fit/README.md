# Correcting a fitted family

Checks and simulation for [the note](../../studies/corrected_fit.pdf). They need NumPy and SciPy.

~~~sh
python3 cost.py             # limiting cost of the correction when the family is right
python3 theory.py           # the exact risk formula and the first-order prediction
python3 simulate.py 200 3   # seven families in one dimension, about four minutes on 24 cores
python3 multid.py 64 3      # normal family in 2, 3 and 5 dimensions
python3 far.py 200 3        # the family is badly wrong
~~~

The Lean proof of Theorem 1 is in [`lean/`](lean/).

`families.py` holds the families, their maximum likelihood fits, the map to normal scores and Mehler's kernel. The simulations print the sample size times the mean squared Hellinger distance. In brackets is the standard error of the difference from the plain fit. "Oracle" is the best blend and `r` in hindsight.
