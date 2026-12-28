from pathlib import Path
from math import sqrt,pi
import numpy as np,json,sys
from collections import Counter
import learner as ln,device,circuit,replay,truth,bench,report
from roots import Grid
from scipy.fft import fftn
def H(p,q):return float(np.linalg.norm(np.sqrt(p)-np.sqrt(q))/sqrt(2))
def mom(g,p):return fftn(p.reshape((g.B,)*g.d)).ravel()
def align(Y,Z):return float(abs(Y-Z*np.exp(1j*np.angle(np.vdot(Z,Y)))).max())
def sector(g,n,r):
    # Explicit |K-l,l> blocks in the physical mode basis, including full relative dimension.
    X=np.rint(bench.cells(g)*g.B-.5).astype(int)
    sub=((X[:,None,:]-X[None,:,:])%g.B)@(1<<(g.bits*np.arange(g.d)))
    F=np.exp(-2j*pi/g.B*(X@X.T))/sqrt(g.M)
    C=F@np.diag(np.sqrt(n/n.sum()))@F.T
    out=np.empty_like(C)
    for k,tags in enumerate(r['tags']):
        # Complete the first column by two controlled real rotations and phases.
        P=np.abs(tags)**2
        def rot(x,y):
            a=np.arctan2(np.sqrt(y),np.sqrt(x));c,s=np.cos(a),np.sin(a)
            return np.array([[c,-s],[s,c]])
        U=np.kron(rot(P[:2].sum(),P[2:].sum()),np.eye(2))
        T=np.zeros((4,4));T[:2,:2]=rot(*P[:2]);T[2:,2:]=rot(*P[2:])
        B=np.eye(g.M,dtype=complex);B[:4,:4]=np.exp(1j*np.angle(tags))[:,None]*(T@U)
        block=F@B@F.conj().T
        j=sub[k];l=np.arange(g.M)
        out[j,l]=block@C[j,l]
    Y=F.conj().T@out@F.conj()
    return np.sum(abs(Y)**2,axis=1)
def run(write=False):
    out=Path('demo');out.mkdir(exist_ok=True)
    errs=[];small=[];aux=[];meta=[]
    def test(g,n,mode='fourier',demo=None):
        q,r=ln.fit(g,n,detail=True)
        text=circuit.export(g,n,r['tags']);p,W=replay.run(text)
        err=[float(abs(q-p).max()),align(W,ln.transform(g,r['Z'],True)),float(abs(p.sum()-1))]
        errs.append(err);assert max(err)<2.e-9,err
        if g.M<=64:
            a,_=device.simulate(text)
            small.append(float(max(abs(p-a))))
            assert small[-1]<1.e-10
            e=float(max(abs(sector(g,n,r)-p)));aux.append(e);assert e<1.e-10
        if demo:
            path=out/(demo+'.qasm')
            if write:path.write_text(text)
            else:assert path.read_text()==text
            # Phase first, then branch rotation, then high tag bit.
            tags=r['tags'];new=np.zeros_like(tags)
            for bit in (0,1):
                w=abs(tags[:,2*bit:2*bit+2])
                a=np.arctan2(w[:,1],w[:,0]);w2=abs(tags[:,2:])**2
                b=np.arctan2(np.sqrt(w2.sum(1)),np.linalg.norm(abs(tags[:,:2]),axis=1))
                a0=np.arctan2(abs(tags[:,1]),abs(tags[:,0]))
                new[:,2*bit:2*bit+2]=np.exp(1j*np.angle(tags[:,0]))[:,None]*np.stack((np.cos(a0),np.sin(a0)),1)*(np.sin(b) if bit else np.cos(b))[:,None]
            qrev=ln.mass(ln.transform(g,r['c'][:,None]*new,True))
            if g.M<=64:
                rev=circuit.export(g,n,tags,True)
                assert max(abs(replay.run(rev)[0]-qrev))<1.e-10
                path=out/(demo+'_reverse.qasm')
                if write:path.write_text(rev)
                else:assert path.read_text()==rev
            if g.d==6:
                h=sum(g.B**i*(1 if i<g.d-1 else g.B-1) for i in range(g.d))
            else:h=2*sum(g.B**i for i in range(g.d))
            pa=ln.fit(g,n,max_order=2)[0]
            shots=np.random.default_rng(701927).multinomial(65536,p/p.sum())
            stats=dict(name=demo,N=int(n.sum()),d=g.d,B=g.B,qubits=g.m+2,gates=len(text.splitlines())-g.m-4,
                       inventory=dict(Counter(x[0] for x in circuit.build(g,n,tags))),h=h,coeff_real=[float(mom(g,f)[h].real) for f in [n/n.sum(),q,qrev,pa,shots/65536]],
                       H_reverse=H(p,qrev),H_pairwise=H(p,pa),pilot_history=r['history'],error=err)
            print(stats,flush=True)
            meta.append(dict(**stats,counts=n.tolist(),p=p.tolist(),qrev=qrev.tolist(),shots=shots.tolist()))
    rng=np.random.default_rng(47987)
    for d,b in ((1,2),(1,3),(2,1),(2,2),(2,3),(3,1),(3,2)):
        g=Grid(d,b)
        for i in range(4):
            n=rng.poisson([.3,3.,10.,50.][i],size=g.M);n[0]+=1
            test(g,n)
    g=Grid(3,2);x=np.rint(bench.cells(g)*g.B-.5).astype(int)
    n=4*np.array([1,2,1,0])[x.sum(1)%4]
    test(g,n,demo='three_axis')
    row=next(x for x in report.read() if x['law']=='joint' and x['N']==4096)
    g=Grid(row['d'],row['bits']);n=g.counts(truth.data(row['law'],g,row['N'],row['seed']))
    test(g,n,demo='six_axis')
    print('gate checks',len(errs)+1,'max probability, amplitude, norm errors',np.max(errs,axis=0))
    print('independent sparse checks',len(small),max(small),'sector checks',len(aux),max(aux))
    path=out/'demo.json'
    if write:path.write_text(json.dumps(meta,indent=1))
    else:
        for a,b in zip(meta,json.loads(path.read_text())):
            for k in ('p','qrev','shots','counts'):assert np.allclose(a[k],b[k],rtol=0.,atol=1.e-10)
if __name__=='__main__':run('--write' in sys.argv)
