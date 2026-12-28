"""Test the implemented QASM law, sparse branch sampler, both relative phases and Gaussian modes."""
import numpy as np,math,json
from pathlib import Path
from collections import Counter
import bench,adaptive as a,chip,device,general
from roots import Grid,fwht
def enumerate_prefix(A,m):
    z=np.zeros(1<<m,complex);p=np.zeros(len(z));e=a.energy(A)
    def rec(b,j,sub,w):
        if not sub:return
        if j==m:
            z[b]=sub[0];p[b]=w;return
        for t in (0,1):
            B=a.fold(sub,t);rec(b+(t<<j),j+1,B,w*a.energy(B)/(2*a.energy(sub)))
    rec(0,0,A,1.)
    assert abs(p.sum()-1)<1e-11
    return z,p
def test_prefix():
    rng=np.random.default_rng(673933);err=0.
    for d in range(2,13):
        D=1<<(d-1)
        for n in (7,91,4096):
            X=rng.integers(4,size=(n,d));A=a.stream(iter(X),d)
            dense=a.signed_summary((X+.5)/4)
            assert np.array_equal(dense,np.array([A.get(j,0.) for j in range(D)]))
            if not A:continue
            w,p=enumerate_prefix(A,d-1)
            assert np.array_equal(w,fwht(dense))
            if d<7:
                assert np.array_equal(w,(1j**(X@a.direction(np.arange(D),d).T%4)).sum(0))
            z=w/n;S=float(abs(z)@abs(z))
            err=max(err,max(abs(p-abs(z)**2/S)))
            ids=np.sort(rng.choice(D,min(D,4),replace=False))
            for t in [0,np.pi/2]:
                r=np.zeros(D,complex);r[ids]=np.exp(1j*t)/math.sqrt(len(ids))
                v=z/np.sqrt(S);mix=(p+abs(r)**2)/2
                plus=np.divide(abs(v+r)**2,2*(abs(v)**2+abs(r)**2),out=np.zeros(D),where=mix>0)
                sub=np.array([mix*plus,mix*(1-plus)])
                err=max(err,float(np.max(abs(sub-a.law_phase(z,S,ids,t)))))
                assert np.allclose(np.sqrt(S*len(ids))*(sub[0,ids]-sub[1,ids]),(z[ids]*np.exp(-1j*t)).real)
    print('prefix and phase max probability error',err)
    assert err<1.e-11
    for d in (20,48,80):
        rows=rng.integers(4,size=(150,d));A=a.stream(rows,d)
        for _ in range(12):
            addr,val=a.sample_prefix(A,d-1,rng)
            assert val==sum(z*(-1)**((k&addr).bit_count()) for k,z in A.items())
        print(d,'variables, 150 rows,',len(A),'occupied; sampled and verified 12 addresses')
def gaussian():
    # Verify two-arm loss convention, retaining full multimode covariance and cross terms.
    rng=np.random.default_rng(159);D=16;w=fwht(np.eye(D)).T/np.sqrt(D)
    r=.7;eta=.8;I=np.eye(D);C=math.cosh(2*r)*I/2;S=math.sinh(2*r)*I/2
    B=np.kron(np.eye(2),w)
    for sig in (1,-1):
        V=np.block([[C,sig*S],[sig*S,C]])
        U=np.c_[I,-sig*I]
        out=U@(eta*B@V@B.T+(1.-eta)*np.eye(2*D)/2)@U.T/eta
        assert np.max(abs(out-I*(math.exp(-2*r)+(1-eta)/eta)))<1.e-12
    print('joint quadrature covariance passed')
def circuits(save):
    folder=Path('demo');folder.mkdir(exist_ok=True)
    allrecords=[];errs=[]
    def test(name,code,p):
        path=folder/(name+'.qasm')
        if save:path.write_text(code)
        assert path.read_text()==code
        y,_=device.simulate(path.read_text())
        e=float(np.max(abs(y-p)));errs.append(e)
        assert e<2.e-11
        cnt=Counter(l.split('(')[0].split()[0] for l in code.splitlines()[4:] if not l.startswith('measure'))
        print(name,'qubits',len(y).bit_length()-1,'max error',e,'ops',sum(cnt.values()),'cx',cnt['cx'],flush=True)
        return y,dict(name=name,error=e,gates=dict(cnt))
    for d,s in [(4,2),(6,3),(10,5),(10,0)]:
        name='signed_'+str(d)+'d_'+str(s)
        seed=1107732+100*d+s
        rng=np.random.default_rng(seed)
        if d==10:X,P,true=bench.truth(s,seed)
        else:
            n=2048;ids=np.arange(s);h=a.direction(ids,d)
            # Independent draws from a mixture of single-harmonic laws.
            x=rng.integers(4,size=(n,d));labels=rng.integers(s,size=n);u=rng.choice(4,n,p=[.45,.25,.05,.25])
            x[:,0]=(u+labels-(x[:,1:]*h[labels,1:]).sum(1))%4
            X=(x+rng.random(x.shape))/4
        A,z,S=bench.prep(X);n=len(X);D=len(z);tau=a.threshold(n,D)
        T,c,R=a.budget(S,tau,D,n)
        y,h=test(name+'_discover',chip.make(A),abs(z)**2/S)
        counts=rng.multinomial(T,y/y.sum());idx=a.screen(counts,c)
        item=dict(name=name,seed=seed,N=n,D=D,A=np.c_[A.real,A.imag].astype(int).tolist(),stages=[h],T=T,c=c,R=R,
            discovery=counts.tolist(),candidates=idx.tolist(),phases=[])
        if len(idx):
            w=np.zeros(len(idx),complex)
            for j,angle in enumerate([0,np.pi/2]):
                y,h=test(name+['_real','_imag'][j],chip.make(A,idx,angle),a.law_phase(z,S,idx,angle).ravel())
                ct=rng.multinomial(R,y/y.sum());item['phases'].append(ct.tolist());item['stages'].append(h)
                w+=1j**j*np.sqrt(S*len(idx))*(ct[idx]-ct[D+idx])/R
            item['model']=[[int(i),float(v.real),float(v.imag)] for i,v in zip(idx,w) if abs(v)>=tau]
        else:item['model']=[]
        print(name,'screened',idx,'model',item['model'],flush=True)
        allrecords.append(item)
    for d in [2,3]:
        g=Grid(d,2);n=1200;counts=np.random.default_rng(6817+d).multinomial(n,np.full(g.M,1/g.M))
        z=general.spectrum(g,counts/n);S=float(abs(z)@abs(z));idx=np.array([1,2,5])
        name='general_'+str(d)+'d'
        item=dict(name=name,N=n,counts=counts.tolist(),fixed_test_candidates=idx.tolist(),stages=[])
        for j,t in enumerate([None,0.,np.pi/2]):
            code=chip.general(g,counts,idx,t) if t is not None else chip.general(g,counts)
            p=a.law_phase(z,S,idx,t).ravel() if t is not None else abs(z)**2/S
            _,h=test(name+['_discover','_real','_imag'][j],code,p);item['stages'].append(h)
        allrecords.append(item)
    if save:(folder/'records.json').write_text(json.dumps(allrecords,indent=1))
    else:
        saved=json.loads((folder/'records.json').read_text())
        for x,y in zip(allrecords,saved):
            for k in ('A','discovery','candidates','phases','model','counts'):
                if k in x:assert np.allclose(x[k],y[k])
    print('total',len(errs),'max gate probability discrepancy',max(errs))
if __name__=='__main__':
    import sys
    test_prefix();gaussian();circuits('--save' in sys.argv)
