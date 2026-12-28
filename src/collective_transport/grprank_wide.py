"""Double-layer column contraction, an independent small-g check on the polynomial algorithm."""
import os
for name in ('MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','BLIS_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[name]='1'
from pathlib import Path
import json,sys,math
import numpy as np
from grprank_transfer import RowTransfer
from grp_rank import sector
def direct(rows,m,b,a,u,phi):
    g=len(rows);d=m//b
    desc=[]
    for k in range(m):
        j=(k%d)*b+k//d
        label=sum(((x>>j)&1)<<i for i,x in enumerate(rows))
        occupied,lookup,gates,_=sector(g,label.bit_count())
        G=np.eye(len(occupied))
        t=.5*a*2.**(-u*(k//d));c,s=math.cos(t),math.sin(t)
        for n,h in gates:
            G[n],G[h]=c*G[n]-s*G[h],s*G[n]+c*G[h]
        L=G[:,lookup[label]]
        pair=np.outer(L,L)
        prev=desc[-1][1] if desc else np.array([0])
        phase=np.exp(1j*phi*np.array([i.bit_count() for i in range(1<<g)])[prev[:,None]&occupied])
        desc.append((j,occupied,G,pair,phase))
    def prob(row,out,mask):
        M=np.ones((1,1))
        for j,occ,G,L,phase in desc:
            M=(phase.T@M@phase.conj())*L
            if mask>>j&1:
                W=G[:,((occ>>row)&1)==((out>>j)&1)]
                M*=W@W.T
            else:M=np.diag(np.diag(M))
        z=M.sum()
        assert abs(z.imag)<1.e-11
        return float(z.real)
    return prob
def run():
    rng=np.random.default_rng(8977021)
    results=[]
    for g,m,b in [(4,40,4),(6,24,3),(8,12,3),(10,6,2)]:
        rows=list(map(int,rng.integers(1<<m,size=g)))
        for a,u,phi in [(1.57,0.,math.pi),(.65,1.,math.pi/2)]:
            op=RowTransfer(rows,m,b,a,u,phi)
            check=direct(rows,m,b,a,u,phi)
            r=int(rng.integers(g));z=op.sample(rng,r)
            mask=(1<<m)-1;out=[]
            for e in [mask,mask//3,3]:
                ta=op.prob(r,z,e);tb=check(r,z,e)
                qa=op.pooled(z,e);qb=sum(check(i,z,e) for i in range(g))/g
                out.append(dict(mask=e,tx=ta,ref=tb,pooled=qa,pooled_ref=qb))
            err=max(max(abs(v['tx']-v['ref']),abs(v['pooled']-v['pooled_ref'])) for v in out)
            assert err<1.e-10
            del op
            results.append(dict(g=g,m=m,b=b,a=a,u=u,phi=phi,rows=rows,r=r,z=z,err=err,probs=out))
    return results
def show(db):
    for r in db:print('g',r['g'],'m',r['m'],'a',r['a'],'max abs discrepancy',r['err'],'selected probability',r['probs'][0]['tx'])
    print('Worst wide error',max(r['err'] for r in db))
if __name__=='__main__':
    path=Path(__file__).with_suffix('.json')
    db=json.loads(path.read_text()) if '--read' in sys.argv else run()
    show(db)
    if '--save' in sys.argv:path.write_text(json.dumps(db,indent=1))
    else:
        for r,s in zip(db,json.loads(path.read_text()),strict=True):
            assert r['z']==s['z'] and abs(r['probs'][0]['tx']-s['probs'][0]['tx'])<1.e-9
