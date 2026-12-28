"""Post-fit exact simulation with more layers or more distinct cuts. No density scoring."""
from pathlib import Path
import sys,time,json,numpy as np
import study,overlap as o,verify,phase_gate
def median(fn,n=3):
    fn()
    times=[]
    for _ in range(n):
        t=time.perf_counter_ns();y=fn();times.append((time.perf_counter_ns()-t)*1.e-6)
    assert abs(y.sum()-1)<1e-10 and min(y)>-1e-12
    return y,float(np.median(times))
def sub(X,m,mask):
    order=[i for i in range(m) if (mask>>(m-1-i))&1]+[i for i in range(m) if not (mask>>(m-1-i))&1]
    return X.reshape([2]*m).transpose(order).reshape(1<<mask.bit_count(),-1),np.argsort(order)
def phase(p,seq):
    x=np.sqrt(p);m=len(p).bit_length()-1;y=x.astype(complex)
    for mask,t in seq:
        X,inv=sub(x,m,mask);Y,_=sub(y,m,mask)
        l,U=np.linalg.eigh(X@X.T)
        Y=(U*np.exp(-1j*t*l))@(U.T@Y)
        y=Y.reshape([2]*m).transpose(inv).ravel()
    return abs(y)**2
def run():
    rng=np.random.default_rng(471152);ring=[];repeated=[]
    for m in [3,4,5,6,8,10,12,14,16]:
        p=rng.exponential(size=1<<m);p/=p.sum()
        masks=[(1<<j)|(1<<((j+1)%m)) for j in range(m)]
        orbit={0}
        for mask in masks:orbit|={x^mask for x in orbit}
        assert len(orbit)==len(p)//2
        u=[(mask,.21) for mask in masks]
        a,t=median(lambda:phase(p,u))
        row=dict(bits=m,masks=len(orbit),phase_ms=t)
        if m<=8:assert abs(phase_gate.qasm_law(phase_gate.compile_qasm(p,u))-a).max()<2e-12
        if m<=10:
            v=[g for mask in masks for g in [(mask,.21),('Z',.61)]][:-1]
            f,dt=median(lambda:verify.raw(p,v))
            row['walk_ms']=dt
            if m<=4:
                import cut_gate
                assert abs(cut_gate.qasm_law(cut_gate.compile_qasm(p,v))-f).max()<2e-12
        ring.append(row);print('ring',row,flush=True)
    for m in [6,9,12,15]:
        p=rng.exponential(size=1<<m);p/=p.sum()
        C=o.Cuts(p,[m//3]*3)
        for n in [1,4,16]:
            order=o.ORDER*n
            f,dt=median(lambda:C.walk(.21,.61,order))
            row=dict(bits=m,rounds=n,compressed_ms=dt,amplitudes=int(C.state(.21,.61,order).size))
            if m<=9:
                a,t=median(lambda:verify.raw(p,C.seq(.21,.61,order)))
                assert max(abs(a-f))<2e-12;row['dense_ms']=t
            repeated.append(row);print('three cuts',row,flush=True)
    return dict(ring=ring,repeated=repeated)
if __name__=='__main__':
    out=run()
    if '--save' in sys.argv:Path('scaling.json').write_text(json.dumps(out,indent=2))
