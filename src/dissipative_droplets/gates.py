"""Independent density-matrix interpreter for the exported OpenQASM 2 subset.
Qubit zero is the low bit. Both branches of every reset are included.
"""
from functools import lru_cache
from itertools import product
from math import cos,sin,sqrt
import re
import numpy as np

# The interpreter uses the serialized gates only. Bit q[j] has weight 2**j.
_IDS = np.arange(8)

@lru_cache(maxsize=256)
def _matrix(op):
    tag,wires = op[:-1].split()
    sites = tuple(map(int,re.findall(r'q\[(\d+)\]',wires)))
    if len(set(sites)) != len(sites) or any(j>=3 for j in sites):
        raise ValueError('Invalid gate wires')
    target = 1 << sites[-1]
    U = np.zeros((8,8),complex)
    if tag in ('cx','ccx') and len(sites) == len(tag):
        mask = sum(1 << j for j in sites[:-1])
        dest = np.where((_IDS & mask)==mask,_IDS^target,_IDS)
        U[dest,_IDS] = 1.
    else:
        if len(sites) != 1:
            raise ValueError('Unsupported gate')
        if tag == 'h':
            W = np.array([[1.,1.],[1.,-1.]])/sqrt(2.)
        elif tag.startswith('ry(') and tag.endswith(')'):
            t = float(tag[3:-1])/2.
            W = np.array([[cos(t),-sin(t)],[sin(t),cos(t)]])
        else:
            raise ValueError('Unsupported gate')
        low = _IDS[(_IDS & target)==0]
        for i,j in product((0,1),repeat=2):
            U[low+i*target,low+j*target] = W[i,j]
    return U


@lru_cache(maxsize=4)
def _indices(site):
    low = _IDS[(_IDS & (1 << site))==0]
    high = low+(1 << site)
    return np.ix_(low,low),np.ix_(high,high)


def _evolve(text,probe=None):
    ops = [line.strip() for line in text.splitlines() if line.strip()]
    if ops[:4] != ['OPENQASM 2.0;', 'include "qelib1.inc";',
                   'qreg q[3];', 'creg c[1];'] or ops[-1] != 'measure q[0] -> c[0];':
        raise ValueError('Expected three qubits and one terminal memory readout')
    rho = np.zeros((8,8),complex)
    rho[0,0] = 1.
    for op in ops[4:-1]:
        if op.startswith('reset '):
            site = int(re.fullmatch(r'reset q\[([0-2])\];',op).group(1))
            zero,one = _indices(site)
            # Add both diagonal blocks of the traced-out bit. No branch is selected.
            nxt = np.zeros_like(rho)
            nxt[zero] = rho[zero]+rho[one]
            rho = nxt
        else:
            U = _matrix(op)
            rho = U @ rho @ U.conj().T
        if probe is not None:
            probe(op,rho)
    if abs(np.trace(rho)-1) > 1.e-9 or np.min(np.linalg.eigvalsh(rho)) < -1.e-9:
        raise ArithmeticError('Invalid final density matrix')
    return rho


def _negativity(rho,site):
    # Transpose the ket and bra index of one qubit, then sum negative magnitudes.
    a = 2-site
    partial = rho.reshape((2,)*6).swapaxes(a,a+3).reshape(8,8)
    eig = np.linalg.eigvalsh(partial)
    return float(np.maximum(0.,-eig).sum())


