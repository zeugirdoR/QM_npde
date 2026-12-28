"""Pointwise example. The chosen radii illustrate the API."""
import numpy as np
from metric_droplet import adaptive, density

rng=np.random.default_rng(87)
X=rng.normal(size=(8192,2))@np.array([[.8,.4],[0.,.25]])
pilot,evaluation=np.split(X,2)
z=np.array([.1,.05])
h=.25
f,G,H=adaptive(pilot,evaluation,z,b=.6,h=h)
print('Pilot Hessian (smoothed estimate)\n', H)
print('Positive metric\n', G)
print('Determinant', np.linalg.det(G))
print('Final support matrix\n', h**2*np.linalg.inv(G))
print('Adapted estimate',f)
print('Sphere at the same radius',density(evaluation,z,h))
print('Simulated with finite measurements',
      adaptive(pilot,evaluation,z,b=.6,h=h,pilot_shots=8192,readout_shots=8192,seed=22)[0])
