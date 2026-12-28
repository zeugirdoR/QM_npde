"""Independent checks of the order, high-rank response, gate programs and API."""
from pathlib import Path
from itertools import combinations
import math,json,sys
import numpy as np
import many,trials,study,swap_gate,truth
from roots import Grid

def polynomial():
    # Multiply Taylor polynomials directly on the joint three-copy state, without the swap contraction.
    p=np.array([.23,.09,.13,.55]);s=np.sqrt(p);d=len(s);j=np.arange(d**3)
    x=j%d;y=j//d%d;z=j//(d*d)
    T=y+d*x+d*d*z;S=x+d*(y^((y^z)&1))+d*d*(z^((y^z)&1))
    perm=np.eye(len(j))
    P=.5*(perm-perm[T]);Q=.5*(perm-perm[S])
    J=np.array([[0.,-1.],[1.,0.]])
    X=np.array([[0.,1.],[1.,0.]])
    Z=np.diag([1.,-1.])
    K=[np.kron(X,J),np.kron(Z,J)]
    def loop(R,a):return [(R,i,t) for i,t in [(0,a),(1,a),(0,-a),(1,-a)]]
    def inv(seq):return [(R,i,-a) for R,i,a in seq[::-1]]
    base=np.kron(np.kron(s,s),s)
    for sg in [1,-1]:
        A=loop(P,1);B=loop(Q,-1)
        if sg==-1:A=inv(A)
        Y=np.zeros((7,d**3,4));Y[0,:,0]=base
        for R,i,a in A+B+inv(A)+inv(B):
            res=Y.copy()
            for h in range(1,len(Y)):
                res[h:]+=(R@Y[:-h])@(np.linalg.matrix_power(a*K[i],h).T/math.factorial(h))
            Y=res
        q=np.stack([sum((Y[l]*Y[h-l]).reshape(-1,d,4).sum(axis=(0,2)) for l in range(h+1)) for h in range(7)])
        expected=2*sg*many.components(p,1)[1]
        print('orientation',sg,'state through 3',abs(Y[1:4]).max(),'density through 3',abs(q[1:4]).max(),'degree 4 peak',abs(q[4]).max(),'error',abs(q[4]-expected).max(),'degree 5',abs(q[5]).max())
        assert abs(Y[1:4]).max()<1e-12 and abs(q[4]-expected).max()<1e-12 and abs(q[5]).max()<1e-12
        assert abs(q[4]).max()>.01

def rankcheck():
    hist=[]
    for k in [2,4,6,8,10]:
        h=k//2;r=1<<k;L=1<<(k-h);D=r*r
        p=trials.signlaw(k);F=many.components(p,k)[1].reshape(r,r)
        c=.4*.6*(.8-.2/L)
        assert np.max(abs(F+c*trials.chars(k)/D))*D<5e-12
        w=np.linalg.svd(F,compute_uv=False)
        assert np.max(abs(w[:L]-c/(r*np.sqrt(L))))<1.e-12 and max(w[L:])<1.e-12
        print('d',2*k,'rank',L,'min bits',2*h,'L1',abs(F).sum(),'rank99',1+np.searchsorted(np.cumsum(w*w),.99*(w@w)))
        hist.append(dict(d=2*k,rank=L,norm1=float(abs(F).sum()),required=2*h))
        if k<=6:
            u=np.sqrt(p).reshape((2,)*(2*k))
            v=np.sqrt(trials.signlaw(k,-1)).reshape(u.shape)
            def rho(s,axes):
                a=s.transpose(axes+tuple(i for i in range(2*k) if i not in axes)).reshape(1<<len(axes),-1)
                return a@a.T
            subs=list(combinations(range(2*k),2*h-1))
            err=max(np.max(abs(rho(u,sub)-rho(v,sub))) for sub in subs)
            print('all maximal small quantum marginals',len(subs),'error',err)
            assert err<1.e-12
    return hist

def verify_gates():
    rng=np.random.default_rng(587060);errs=[]
    for m in (2,3,4):
        p=rng.dirichlet(np.ones(1<<m))
        for k in range(1,m):
            for compact in [False,True]:
                for u in [.25,1/3,.76]:
                    for sign in [1,-1]:
                        for mode in ('none','block','all'):
                            if m==4 and k!=2:continue
                            qasm=swap_gate.compile_qasm(p,k,np.arcsin(np.sqrt(u)),sign,mode,compact)
                            q=swap_gate.qasm_law(qasm)
                            errs.append(np.max(abs(q-many.exact(p,k,u,sign,mode))))
    print('serialized tests',len(errs),'maximum error',max(errs))
    assert max(errs)<2.e-12

def examples(save):
    u,sg=study.read('frozen.json')['coherent']
    learned=many.fit(truth.data('curve',Grid(2,2),96,445533),2)
    a=(3+np.sqrt(3))/6
    examples={}
    for name,p,k,t,choices in [('parity',trials.signlaw(1,h=1),1,a,('none','block','all')),
                              ('rank2',trials.signlaw(2),2,a,('none','block')),
                              ('learned',learned.p,2,u,('none','block','all'))]:
        event=np.flatnonzero(p>1/len(p))
        row=examples[name]=dict(p=p.tolist(),event=event.tolist(),k=k,u=float(t),programs={})
        for mode in choices:
            for sign in [sg,-sg] if name!='learned' else [sg]:
                tag=name+('_minus' if sign<0 else '_plus')+'_'+mode+'.qasm'
                expected=swap_gate.compile_qasm(p,k,np.arcsin(np.sqrt(t)),sign,mode)
                if save:Path(tag).write_text(expected)
                emitted=Path(tag).read_text()
                assert emitted==expected
                law=swap_gate.qasm_law(emitted);err=np.max(abs(law-many.exact(p,k,t,sign,mode)))
                assert err<2.e-12
                inv=swap_gate.inventory(emitted)
                row['programs'][tag]=dict(probabilities=law.tolist(),frequency=float(law[event].sum()),gates=inv,max_error=float(err))
                print(tag,inv['width'],inv['cx_equiv'],round(law[event].sum(),10),err)
    if save:Path('examples.json').write_text(json.dumps(examples,indent=2))
    else:
        old=study.read('examples.json')
        for tag,z in examples.items():
            for file,v in z['programs'].items():
                np.testing.assert_allclose(v['probabilities'],old[tag]['programs'][file]['probabilities'],atol=1e-12,rtol=0)
    assert np.allclose(learned.from_counts({'0010':5,2:1,3:2})[2:4],[.75,.25])
    assert np.allclose(learned.query([[0.,0.],[.28,0]],learned.p),16*learned.p[:2])
    assert learned.program(u,sg)==Path('learned_minus_none.qasm').read_text()
    p=np.outer([.13,.87],[.25,.75]).ravel()
    assert np.allclose(many.exact(p,1,.71,1),p)
    print('Product, readout, query and compilation checks passed.')
if __name__=='__main__':
    polynomial();rankcheck();verify_gates();examples('--save' in sys.argv)
