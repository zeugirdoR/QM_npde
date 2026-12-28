"""Sequential classical sampler of every address in a fresh-leaf exchange star.

The simulated measurement of a spent leaf commutes with every later pulse.
No gate choice depends on any sampled address. Run as
    python network_sample.py > network_sample.txt
"""
from network_scale import draw
import numpy as np
from pathlib import Path
import time, json

def weights(v,x,c,s):
    # <v|x> is shared by the entire categorical distribution.
    return c*c*abs(x)**2 + s*s*abs(v)**2 + 2*c*s*np.imag((np.vdot(v,x)*x.conj())*v)

def next_hub(v,x,c,s,z):
    h = c*x[z]*v - (1j*s*v[z])*x
    return h/np.linalg.norm(h)

def categorical(p,rng):
    # Tiny floating point negative residuals can occur for a zero weight.
    cumulative = np.cumsum(np.maximum(p,0))
    return int(np.searchsorted(cumulative,rng.random()*cumulative[-1],side='right'))

def shot(X,angles,rng):
    """Stream rows once. Keep the hub, temporary work arrays and the outputs."""
    rows = iter(X)
    v = next(rows)
    out = []
    for x,a in zip(rows,angles,strict=True):
        c,s = np.cos(a),np.sin(a)
        z = categorical(weights(v,x,c,s),rng)
        v = next_hub(v,x,c,s,z)
        out.append(z)
    return (categorical(abs(v)**2,rng),*out)  # Hub first, then leaves in order.

def enumerate_probs(v,X,angles):
    # Exhaustive test only. Exponential cost in the number of leaves.
    if not len(angles):
        return abs(v)**2
    x = X[0]
    c,s = np.cos(angles[0]),np.sin(angles[0])
    p = weights(v,x,c,s)
    assert min(p)>=-1.e-14 and abs(sum(p)-1)<1.e-12
    ans = np.zeros((len(v),)*(len(X)+1))
    for z,b in enumerate(p):
        if b>1.e-15:
            ans[:,z] = b*enumerate_probs(next_hub(v,x,c,s,z),X[1:],angles[1:])
    return ans

def exhaustive():
    rng = np.random.default_rng(8339473)
    errors = []
    for D,L in ((2,6),(4,4),(8,3),(16,2)):
        for case in range(5):
            X = draw(rng,D,L)
            a = rng.uniform(-1.35,1.35,L)
            if case==1:
                X[1:] = X[0]
            if case==2:
                X = X*np.exp(1j*rng.uniform(0,2*np.pi,X.shape))
            if case==3:
                X = np.eye(D)[rng.integers(D,size=L+1)]
            if case==4:
                a[0] = np.pi/2
            psi = X[0]
            for x in X[1:]:
                psi = psi[...,None]*x
            for j,t in enumerate(a,1):
                psi = np.cos(t)*psi - 1j*np.sin(t)*psi.swapaxes(0,j)
            p = enumerate_probs(X[0],X[1:],a)
            assert abs(p.sum()-1)<1e-12
            errors.append(float(np.max(abs(p-abs(psi)**2))))
    assert max(errors)<1.e-12
    return dict(exhaustive_instances=len(errors),max_abs_joint_error=max(errors))

def bench(D,L):
    X = draw(np.random.default_rng(261205613+D*10000+L),D,L)
    a = 0.15 * (-1.)**np.arange(L)
    rng = np.random.default_rng(90903117)
    shot(X,a,rng)
    ts = []
    for _ in range(11):
        start = time.perf_counter_ns()
        y = shot(X,a,rng)
        ts.append((time.perf_counter_ns()-start)/1.e6)
        assert len(y)==len(X) and min(y)>=0 and max(y)<D
    return dict(D=D,L=L,times_ms=ts,median_ms=float(np.median(ts)))

if __name__=="__main__":
    checks = exhaustive()
    print("Exact joint address sampler. Exhaustive verification",checks)
    print("Single thread. Real positive synthetic roots. One complete shot from supplied roots.")
    print("D L median_ms")
    results = []
    for D,L in [(4096,l) for l in (4,8,16,32,64,128,256)] + [(65536,32)]:
        r = bench(D,L)
        print(D,L,"%.6f"%r['median_ms'])
        results.append(r)
    Path('network_sample.json').write_text(json.dumps(dict(checks=checks,rows=results),indent=2)+"\n")
