"""Independent validation of the scattering lift, compiled gates and measured output."""
import json,sys
from pathlib import Path
import numpy as np
from collections import Counter
from math import pi,sqrt
from scipy.fft import fftn,ifftn
from roots import Grid
import channels as ch,circuit,device
def h(p,q):return float(np.linalg.norm(np.sqrt(p)-np.sqrt(q))/sqrt(2))
def tv(p,q):return float(abs(p-q).sum()*.5)
def lab(g):
    return ((np.arange(g.M)[:,None]>>(g.bits*np.arange(g.d)))&(g.B-1))
def diff(g):
    A=lab(g)
    return ((A[:,None,:]-A[None,:,:])%g.B)@(1<<(g.bits*np.arange(g.d)))
def via_sectors(g,n,t,ops):
    # In the Fourier representation of the two real space particle addresses, explicitly
    # reconstruct every conserved K-sector and scatter it with the same matrix.
    M=g.M;sh=(g.B,)*g.d;sub=diff(g)
    unit=fftn(np.eye(M).reshape(sh+(M,)),axes=tuple(range(g.d)),norm='ortho').reshape(M,M)
    P=np.array([[0.,1.],[1.,0.]]);R=np.array([[0.,-1.],[1.,0.]])
    def tensor(ms):
        a=np.array([[1.]])
        for m in ms[::-1]:a=np.kron(a,m)
        return a
    V=tensor([ch.local(g.B,t)]*g.d)
    A=np.diag(np.sqrt(n/n.sum()));C=unit@A@unit.T
    kk=np.arange(M);U=np.eye(2**g.d)
    for i,j,u in ops:
        G=tensor([R if a==i else P if a==j else np.eye(2) for a in range(g.d)])
        U=(np.cos(u)*np.eye(len(U))+np.sin(u)*G)@U
    # Initial relative state |0...0> and local isometry. Extend by a Householder reflection.
    start=V[:,0];e=np.eye(M)[:,0]
    w=e-start
    prep=np.eye(M)-2*np.outer(w,w)/(w@w) if w@w>1.e-16 else np.eye(M)
    Vrel=(np.eye(M)+V@(U-np.eye(len(U)))@V.T)@prep
    Frel=unit@Vrel@unit.conj().T
    out=np.empty_like(C)
    for K in range(M):out[kk,sub[K]]=Frel@C[kk,sub[K]]
    Y=unit.conj().T@out@unit.conj()
    return Y
def run(write=False):
    folder=Path('demo');folder.mkdir(exist_ok=True)
    rng=np.random.default_rng(65199);err=[];sec=[];rec=[]
    def compare(g,n,t,ops,case=None):
        target=ch.kernel(g,t,ops)
        q=ch.convolve(ch.empirical(g,n),fftn(target))
        code=circuit.export(g,n,t,ops);p,v=device.simulate(code)
        assert max(v)<g.M**2
        Y=np.zeros((g.M,g.M),complex)
        for j,w in v.items():Y[j%g.M,j//g.M]=w
        if g.M<=128:
            D=via_sectors(g,n,t,ops)
            sec.append(float(abs(D-Y).max()));assert sec[-1]<2.e-10
        kcode=circuit.export(g,n,t,ops,True);k,_=device.simulate(kcode)
        dv=float(max(abs(q-p)));dk=float(max(abs(k-target.ravel())))
        err.append([dv,dk]);assert max(dv,dk)<1.e-10
        if case:
            for name,text in [(case,code),(case+'_kernel',kcode)]:
                path=folder/(name+'.qasm')
                if write:path.write_text(text)
                else:assert path.read_text()==text
            rec.append(dict(case=case,d=g.d,bits=g.bits,t=t,counts=n.tolist(),pulses=ops,prob=p.tolist(),
              register=code.splitlines()[2],gates=len(code.splitlines())-g.m-4,
              kernel_register=kcode.splitlines()[2],kernel_gates=len(kcode.splitlines())-g.m-4))
        return p
    for d,b in ((1,2),(2,2),(2,3),(3,2),(4,2)):
        g=Grid(d,b)
        for t in (0.,.03125,.25,2.,32.):
            n=np.bincount(rng.integers(g.M,size=10),minlength=g.M)
            ops=[(i,j,float(rng.uniform(-2,2))) for i in range(d) for j in range(d) if i!=j]
            compare(g,n,t,ops)
    # Repeated coordinates and a second data set with non-Clifford angles.
    g=Grid(3,2);A=lab(g)
    metrics=[]
    for ix,rows in enumerate(([0,21]*8,[0,21,0,21,0,21,0,21,0,21,0,21,0,21,1,20,5,16,0,21])):
        X=(A[rows]+.5)/g.B;n=g.counts(X);t,ops=ch.estimate(g,X,info_only=True)
        assert len(ops)==3
        code='equal' if not ix else 'noisy'
        q=compare(g,n,t,ops,code+'_forward');p=compare(g,n,t,ops[::-1],code+'_reverse')
        mask=(A[:,0]-A[:,1])%2==0
        draws=np.random.default_rng(11705+ix);a=draws.multinomial(4096,q/q.sum());b=draws.multinomial(4096,p/p.sum())
        metric=dict(name=code,t=t,angles=[x[-1] for x in ops],TV=tv(q,p),H=h(q,p),event_forward=float(q[mask].sum()),event_reverse=float(p[mask].sum()),hits_forward=int(a[mask].sum()),hits_reverse=int(b[mask].sum()))
        print(metric,rec[-1]['register'],rec[-1]['gates'],rec[-1]['kernel_register'],rec[-1]['kernel_gates'])
        metrics.append(dict(**metric,shots=[a.tolist(),b.tolist()]))
    print('Full and kernel-only circuits',2*len(err),'maximum mass errors',np.max(err,axis=0))
    print('Explicit momentum block comparisons',len(sec),'maximum amplitude error',max(sec))
    path=folder/'checks.json'
    if write:path.write_text(json.dumps(dict(cases=rec,experiments=metrics,errors=err,sector_error=sec),indent=1))
    else:
        old=json.loads(path.read_text())
        for x,y in zip(rec,old['cases']):assert max(abs(np.array(x['prob'])-np.array(y['prob'])))<1.e-11
        for x,y in zip(metrics,old['experiments']):assert x['shots']==y['shots']
if __name__=='__main__':run('--write' in sys.argv)
