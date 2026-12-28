"""Gate-level and independent dense checks, order witness and sparse large-grid tests."""
import json,sys
from pathlib import Path
import numpy as np
from math import pi,sqrt,log
from collections import Counter
from roots import Grid
import pair,circuit,dense,device

def H(p,q):return float(np.linalg.norm(np.sqrt(p)-np.sqrt(q))/sqrt(2))
def TV(p,q):return float(np.abs(p-q).sum()/2)
def run(rebuild=False):
    out=Path('demo');out.mkdir(exist_ok=True)
    rng=np.random.default_rng(97031);errors=[];denseerr=[];sparseerr=[];multilayer=[]
    def replay(g,n,keep,layers,filename=None):
        text=circuit.export(g,n,keep,layers)
        if filename:
            if rebuild:(out/filename).write_text(text)
            else:assert (out/filename).read_text()==text
        p,v=device.simulate(text)
        assert max(v)<g.M**2
        ref,Y=dense.run(g,n,keep,layers)
        # Reconstruct both-register state and apply only the missing reference inverse.
        W=np.zeros((g.M,g.M),complex)
        for j,a in v.items():W[j%g.M,j//g.M]=a
        W=np.fft.fftn(W.reshape((g.M,)+(g.B,)*g.d),axes=tuple(range(1,g.d+1)),norm='ortho').reshape(W.shape)
        errors.append([np.max(abs(p-ref)),np.max(abs(W-Y))])
        assert max(errors[-1])<1.e-10
        return p,Y
    for d,b in ((2,1),(1,2),(1,3),(3,1),(2,2),(4,1),(5,1),(2,3)):
        g=Grid(d,b)
        for j in range(10):
            n=rng.integers(0,1+j%4+1,g.M)
            if not n.sum():n[0]=1
            v,l,keep=pair.spectral(g,n)
            q,info=pair.apply(v,l,g.M)
            Y=pair.apply(v,l,g.M,return_state=True)
            layers=[('E',pi/4),('S',info['beta'])]
            ref,Z=dense.run(g,n,keep,layers)
            denseerr.append(max(np.max(abs(q-ref)),np.max(abs(Y-Z))))
            assert denseerr[-1]<1.e-11 and info['dc_gain']>=-1.e-12
            if j<2:replay(g,n,keep,layers)
            if j==2 and g.m<=5:
                layers=[(op,float(rng.uniform(-1.45,1.45))) for op in 'SESSEESE']
                replay(g,n,keep,layers)
        if g.M>=16:
            for count in (1,2,3):
                n=np.zeros(g.M,int);ids=rng.choice(g.M,count,replace=False);n[ids]=1
                keep=pair.spectral(g,n)[2];assert keep.sum()==1
                for depth in (1,2,5,23,80):
                    layers=[(op,float(rng.uniform(-1.45,1.45))) for op in 'ES'*depth]
                    q,w=pair.sparse_depth(g,n[ids],layers)
                    p=np.full(g.M,q[-1]);p[ids]=q[:-1]
                    ref,Z=dense.run(g,n,keep,layers)
                    sparseerr.append(float(max(abs(p-ref))))
                    assert sparseerr[-1]<1.e-11
    # Two order witnesses, fixed input counts with both couplings active.
    examples=[]
    for B in (4,8):
        g=Grid(2,B.bit_length()-1)
        n=np.zeros(g.M,int);n[[0,1,1+B]]=[8,3,1]
        v,l,keep=pair.spectral(g,n);q,meta=pair.apply(v,l,g.M)
        layers=[('E',pi/4),('S',meta['beta'])]
        p,Y=replay(g,n,keep,layers,'order_ES_%d.qasm'%(4*g.m))
        r,_=replay(g,n,keep,layers[::-1],'order_SE_%d.qasm'%(4*g.m))
        assert max(abs(p-q))<1.e-10
        # Fixed event and all observations, before drawing any shots.
        event=n>0
        seed=87054+B;draw=np.random.default_rng(seed)
        x=draw.multinomial(4096,p/p.sum());y=draw.multinomial(4096,r/r.sum())
        svals=np.linalg.svd(Y,compute_uv=False)
        op=circuit.build(g,n,keep,layers)
        vals=dict(B=B,counts=n.tolist(),mask=keep.astype(int).tolist(),beta=meta['beta'],seed=seed,
                  ES=p.tolist(),SE=r.tolist(),shots_ES=x.tolist(),shots_SE=y.tolist(),
                  occupied_ES=float(p[event].sum()),occupied_SE=float(r[event].sum()),
                  hits_ES=int(x[event].sum()),hits_SE=int(y[event].sum()),TV=TV(p,r),H=H(p,r),
                  rank=int(np.linalg.matrix_rank(Y,tol=1.e-10)),min_sv=float(svals[-1]),
                  entropy=float(-np.sum(svals**2*np.log2(svals**2))),gate_counts=dict(Counter(k[0] for k in op)),gates=len(op))
        examples.append(vals)
        print('witness',B,{k:v for k,v in vals.items() if not isinstance(v,(list,dict))})
    sparse=[]
    for d in (16,32,64):
        g=Grid(d,2);N=4096;counts=np.ones(N,int)
        base,meta=pair.sparse(g,counts);u=meta['beta']
        for depth in (1,32,256):
            q,w=pair.sparse_depth(g,counts,[('E',pi/4),('S',u)]*depth)
            if depth==1:assert max(abs(q-base))<1.e-10
            S=len(counts);miss=float(q[-1]*(g.M-S))
            hu=sqrt(max(0.,1.-(np.sqrt(q[:-1]).sum()/sqrt(g.M)+sqrt(miss*(1.-S/g.M)))))
            sparse.append(dict(d=d,rounds=depth,w=w,unseen=miss,H_uniform=hu))
            print('sparse',sparse[-1])
    print('gate program count, maximum probability and amplitude errors',len(errors),np.max(errors,axis=0))
    print('direct dense checks',len(denseerr),max(denseerr),'sparse checks',len(sparseerr),max(sparseerr))
    a=dict(examples=examples,sparse=sparse,gate_errors=np.asarray(errors).tolist(),dense_errors=denseerr,sparse_errors=sparseerr)
    path=out/'verify.json'
    if rebuild:path.write_text(json.dumps(a,indent=1))
    else:
        z=json.loads(path.read_text())
        for i,j in zip(z['examples'],examples):
            for k in ['ES','SE','shots_ES','shots_SE','TV','H','hits_ES','hits_SE']:assert np.allclose(i[k],j[k],atol=1.e-11,rtol=0.)
        assert len(z['sparse'])==len(sparse)
        for i,j in zip(z['sparse'],sparse):
            for k in i:assert abs(i[k]-j[k])<1.e-10
    return a
if __name__=='__main__':run('--write' in sys.argv)
