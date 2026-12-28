"""Independently regenerate continuous target weights for the five primary laws."""
import numpy as np
from truth import CASES, continuous_weights
from roots import Grid

if __name__ == '__main__':
    for name,d,b in CASES:
        if d*b != 12:
            continue
        w = continuous_weights(name, Grid(d,b))
        ref = np.load('weights_'+name+'.npy')
        err = float(np.max(np.abs(w-ref)))
        print(name, err)
        assert w.shape == ref.shape and err < 1.e-11
