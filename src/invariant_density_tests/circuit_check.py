"""A general multivariate density-estimation circuit and a matched classical method.

Represent each observation in [0,1)^d on a b-bit-per-coordinate grid. Encode a
uniformly chosen training row label x as a computational basis state, then
apply H^m D H^m, m=db. D consists of Rz rotations and pairwise ZZ interactions.
Every readout contributes to a normalized histogram, a piecewise constant
density. Increase b with training size for finer resolution. The example uses
d=4, b=3, so the emitted OpenQASM 2 program runs one 12-qubit conditional trial.
The fit uses a fresh uniformly chosen row WITH replacement per shot, so the
conditional aggregate counts are multinomial. No outcome is postselected.

D is diagonal in the bit basis. Thus <y|H D H|x> is the Walsh transform of
diag(D) at y XOR x divided by M=2^m. The measurement law is a convolution of
the empirical distribution with the squared transform. A classical Walsh
transform computes this conditional mean in O(N*d+M*log M) operations, O(M)
extra space with batched row input, and no circuit shots. Conditional Jensen
guarantees this ideal mean density has no larger expected H² or TV loss than
the empirical output histogram of that same circuit. This argument does not
compare runtime at arbitrary M, or rule out differently designed circuits.

For the example, select a common gate-angle multiplier by a starting split
of 75% for training and 25% for validation, using held-out log loss, with
a small floor for validation only. A classical computer computes the
candidate probabilities. Grant the same choice to the simulated circuit.
Refit on the whole sample. An alternative classical fit tunes circular
Gaussian smoothing with the same validation split.

The continuous test law is the Markov chain on the unit circle with uniform
first coordinate and transition density 1+rho*cos(2*pi*(x_j-x_{j-1})).
Only the data generator and independent evaluator use this law. No fitting
procedure sees its density. Continuous integrals are estimated by randomized
Sobol quadrature on the unit cube, not by comparing binned truths.
"""
import time
from pathlib import Path
import numpy as np
from scipy.stats import qmc

d,b=4,3
m=d*b
B,M=2**b,2**m
N=65536
rho=.8
shots=65536
grid=np.linspace(0,1.25,11)

# Use validation only for choosing an angle. Refit on all rows after selection.

def encode(x):
    if x.ndim!=2 or x.shape[1]!=d or not np.all((x>=0)&(x<1)):
        raise ValueError('Expect rows in the unit cube, with upper endpoint excluded.')
    return ((x*B).astype(np.int64) @ (1 << (b*np.arange(d))))

def gates(scale):
    # Weak mixing of coarse bits, stronger mixing of fine bits. The multiplier is fit without the test law.
    # A nonzero ZZ phase couples corresponding bits of neighboring coordinates.
    for i in range(m):
        yield (i,),scale*.88*2.**(-(i%b))
    for j in range(1,d):
        for l in range(b):
            yield ((j-1)*b+l,j*b+l),scale*.54*2.**(-l)

def emit(label,scale):
    lines=['OPENQASM 2.0;','include "qelib1.inc";',f'qreg q[{m}];',f'creg c[{m}];']
    for i in range(m):
        if (int(label)>>i)&1: lines.append(f'x q[{i}];')
    lines.extend(f'h q[{i}];' for i in range(m))
    for targets,t in gates(scale):
        if len(targets)==2:
            cx=f'cx q[{targets[0]}],q[{targets[1]}];'
            lines.append(cx)
        lines.append(f'rz({t:.17f}) q[{targets[-1]}];')
        if len(targets)==2:lines.append(cx)
    lines.extend(f'h q[{i}];' for i in range(m))
    lines.extend(f'measure q[{i}] -> c[{i}];' for i in range(m))
    return '\n'.join(lines)+'\n'

def statevector(text):
    """Evaluate the emitted gate list directly, independently of the fast transform."""
    import re
    ix=np.arange(M)
    psi=np.zeros(M,complex); psi[0]=1.
    for line in text.splitlines()[4:]:
        if line.startswith('measure'):continue
        wires=list(map(int,re.findall(r'q\[(\d+)\]',line)))
        i=wires[0]
        bit=(ix>>i)&1
        if line.startswith('cx '):
            psi=psi[ix^(bit<<wires[1])]
        elif line.startswith('x '):
            psi=psi[ix^(1<<i)]
        elif line.startswith('h '):
            psi=((1-2*bit)*psi+psi[ix^(1<<i)])/np.sqrt(2.)
        elif line.startswith('rz('):
            angle=float(line.split('(')[1].split(')')[0])
            psi*=np.exp(-.5j*angle*(1-2*bit))
        else:raise ValueError(line)
    assert np.isclose(np.vdot(psi,psi),1.)
    return abs(psi)**2

def walsh(v):
    out=v.copy()
    step=1
    while step<len(out):
        blocks=out.reshape(-1,2*step)
        left=blocks[:,:step].copy()
        blocks[:,:step]+=blocks[:,step:]
        blocks[:,step:]=left-blocks[:,step:]
        step*=2
    return out

def kernel(scale):
    idx=np.arange(M)
    phases=np.zeros(M)
    for targets,t in gates(scale):
        parity=np.zeros(M,dtype=int)
        for i in targets:parity^=(idx>>i)&1
        phases+=t*(1-2*parity)
    return abs(walsh(np.exp(-.5j*phases))/M)**2

def smooth(hist,scale):
    # Include kernel computation in the timing even though it can be cached.
    y=walsh(walsh(hist)*walsh(kernel(scale)))/M
    assert min(y)>-1e-12 and abs(y.sum()-1)<1e-11
    y=np.maximum(y,0.)
    return y/y.sum()

def fit(x):
    labels=encode(x)
    split=3*len(x)//4
    train=np.bincount(labels[:split],minlength=M)/split
    valid=np.bincount(labels[split:],minlength=M)/(len(x)-split)
    # The modest uniform component is for validation log scores only.
    losses=[-valid@np.log(.999*smooth(train,c)+.001/M) for c in grid]
    scale=grid[np.argmin(losses)]
    hist=np.bincount(labels,minlength=M)/len(x)
    return hist,smooth(hist,scale),scale

def gaussian_fit(x):
    # Additional classical baseline on the same grid. Circular Gaussian
    # smoothing is suited to the periodic test distribution.
    labels=encode(x)
    split=3*len(x)//4
    train=np.bincount(labels[:split],minlength=M)/split
    valid=np.bincount(labels[split:],minlength=M)/(len(x)-split)
    def filt(prob,sd):
        if sd==0:return prob
        r=np.minimum(np.arange(B),B-np.arange(B))
        w=np.exp(-.5*(r/sd)**2); w/=w.sum()
        probs=prob.reshape((B,)*d)
        for axis in range(d):
            probs=sum(c*np.roll(probs,shift,axis=axis) for shift,c in enumerate(w))
        return probs.ravel()
    widths=np.linspace(0,1,11)
    losses=[-valid@np.log(.999*filt(train,z)+.001/M) for z in widths]
    sd=widths[np.argmin(losses)]
    hist=np.bincount(labels,minlength=M)/len(x)
    return filt(hist,sd),sd

def sample(rng):
    x=rng.random((N,d))
    # Invert the monotone CDF by bisection. No rejected observations.
    u=x[:,1:].copy()
    lo=np.zeros_like(u); hi=np.ones_like(u)
    for _ in range(48):
        v=(lo+hi)*.5
        mask=v+rho*np.sin(2*np.pi*v)/(2*np.pi)<u
        lo=np.where(mask,v,lo); hi=np.where(mask,hi,v)
    x[:,1:]=(x[:,:1]+np.cumsum((lo+hi)*.5,axis=1))%1
    return x

def evaluate(prob,seed):
    z=qmc.Sobol(d,scramble=True,seed=seed).random_base2(19)
    p=np.prod(1+rho*np.cos(2*np.pi*np.diff(z,axis=1)),axis=1)
    cells=encode(z)
    assert np.all(np.bincount(cells,minlength=M)==len(z)//M)
    q=M*prob[cells]
    return .5*np.mean((np.sqrt(p)-np.sqrt(q))**2), .5*np.mean(abs(p-q))

def run():
    rng=np.random.default_rng(183937)
    x=sample(rng)
    label=int(encode(x[:1])[0])
    hist,q,scale=fit(x)
    gauss,width=gaussian_fit(x)
    print('Held-out angle multiplier, classical Gaussian width in cells',scale,width)
    text=emit(label,scale)
    Path('droplet_example.qasm').write_text(text)
    w=kernel(scale)
    labels=[0,1,label,M-1,137,871,2327]
    err=max(np.max(abs(statevector(emit(a,scale))-w[np.arange(M)^a])) for a in labels)
    assert err<1e-12 and abs(w.sum()-1)<1e-12
    print('Dimensions, bits per coordinate, qubits, cells, training rows, shots',d,b,m,M,N,shots)
    print('Example row label, entangling gates (CX), max gate simulation discrepancy',label,text.count('cx '),err)
    # Direct dense convolution cross-check on selected output bins.
    for y in labels:
        assert abs(q[y]-hist@w[np.arange(M)^y])<1e-13
    timing=[]
    for _ in range(21):
        t=time.perf_counter()
        hist,q,scale=fit(x)
        timing.append(time.perf_counter()-t)
    print('Classical median ms from raw matrix to all bin probabilities, single host',1000*np.median(timing))
    print('Continuous H^2 and TV, means over eight common Sobol scrambles')
    for name,prob in [('raw empirical histogram',hist),('tuned classical Gaussian',gauss),('exact classical circuit mean',q)]:
        vals=np.array([evaluate(prob,seed) for seed in range(8)])
        print(name,vals.mean(0),'quadrature SE',vals.std(0,ddof=1)/np.sqrt(len(vals)))
    # Exact output sampling via the derived law. This is NOT hardware timing.
    values=[]
    for i in range(48):
        prob=rng.multinomial(shots,q)/shots
        values.append(evaluate(prob,i%8))
    print('Finite-shot circuit simulation, 48 repetitions conditional on one training set')
    print('mean',np.mean(values,axis=0),'SD across repetitions',np.std(values,axis=0,ddof=1))
    print('The quality check is synthetic. A circuit sample is not a density evaluation.')
if __name__=='__main__':run()
