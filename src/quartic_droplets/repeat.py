"""Compressed simulation with arbitrary real pulses, fixed strong set and two persistent registers."""
import numpy as np
from scipy.fft import fftn,ifftn
from math import sqrt,cos,sin,pi
import pair,dense,truth,report,json
from roots import Grid
from pathlib import Path

def simulate(g,n,keep,layers):
    M=g.M;z=sqrt(M);shape=(g.B,)*g.d;ax=tuple(range(g.d))
    def F(x):return fftn(x.reshape(shape+x.shape[1:]),axes=ax,norm='ortho').reshape(x.shape)
    def I(x):return ifftn(x.reshape(shape+x.shape[1:]),axes=ax,norm='ortho').reshape(x.shape)
    def conv(x,y):return z*F(I(x)*I(y))
    def P(x):return I(F(x)*keep.reshape((-1,)+(1,)*(x.ndim-1)))
    W=~keep;Lp=keep.copy();Lp[0]=False
    b=np.sqrt(n/n.sum());c=F(b);l=I(c*keep).real;h=b-l
    # K-wise sums within the non-anchor pairs.
    r0=conv(c,c)-2*c[0]*c;mix=conv(c*Lp,c*W)
    j=np.rint(conv(Lp.astype(float),W.astype(float)).real)
    A=c[0]*c;B=A.copy();A[0]=B[0]=r0[0]=mix[0]=j[0]=0.
    f=np.zeros(M,complex);g1=f.copy();g2=f.copy();alpha=0.
    for op,a in layers:
        C,S=cos(a),sin(a)
        if op=='E':
            A[W],B[W]=C*A[W]-S*B[W],S*A[W]+C*B[W]
            g1,g2=C*g1-S*g2,S*g1+C*g2;alpha+=a
        elif op=='S':
            R=(r0+2*(cos(alpha)-1)*mix+(M-2-2*j)*f+j*(g1+g2))/sqrt(M-2)
            add=((C-1)*R-S*B)/sqrt(M-2)
            B=C*B+S*R
            f+=add;g1+=add;g2+=add
        else:raise KeyError(op)
    u=g1-f;v=g2-f
    mu=cos(alpha)+sin(alpha);nu=cos(alpha)-sin(alpha)
    # Apply the Hankel corrections also to anchors, then compensate their columns and rows.
    da=A-c[0]*c*np.where(W,nu,1.)-f-W*u
    db=B-c[0]*c*np.where(W,mu,1.)-f-W*v
    da[0]=db[0]=0.
    e=np.full(M,1/z)
    J=np.stack((l,h,I(da).real,e),axis=1)
    K=np.stack((l+mu*h,nu*l+h,e,I(db).real),axis=1)
    d=z*I(f).real;U=z*I(u).real;V=z*I(v).real
    # Spatial matrix Y=JK^T + diag(d) + (I-P) diag(U) P + P diag(V) (I-P).
    q=(J@(K.T@K)*J).sum(1)+2*d*(J*K).sum(1)+d*d
    if not (np.any(U) or np.any(V)):return q.clip(min=0)
    pk=P(K).real
    tmp=U[:,None]*pk
    ZK=tmp-P(tmp).real+P(V[:,None]*(K-pk)).real
    q+=2*(J*ZK).sum(1)
    kernel=I(keep.astype(float)).real/z
    diagZ=kernel[0]*(U+V)-conv(kernel**2,U+V).real
    q+=2*d*diagZ
    q+=conv(kernel**2,V*V).real
    ix=np.flatnonzero(keep)
    # Only the retained columns of the Fourier matrix are required.
    for i in range(0,len(ix),24):
        keys=ix[i:i+24];basis=np.zeros((M,len(keys)))
        basis[keys,np.arange(len(keys))]=1.
        L=I(basis)
        x=U[:,None]*L
        q+=np.sum(abs(x-P(x))**2,axis=1)-np.sum(abs(P(V[:,None]*L))**2,axis=1)
    assert min(q)>-1.e-9 and abs(q.sum()-1)<1.e-9,(q.min(),q.sum())
    return q.clip(min=0)
def check():
    rng=np.random.default_rng(649823);errors=[]
    for d,b in ((2,1),(1,3),(3,1),(2,2),(4,1),(3,2),(2,3),(4,2)):
        g=Grid(d,b)
        for it in range(12):
            n=rng.poisson(3.,g.M)
            keep=pair.spectral(g,n,tau=.15+.05*it)[2]
            layers=[('ES'[int(rng.integers(2))],rng.uniform(-2,2)) for i in range(2+it*3)]
            q=simulate(g,n,keep,layers)
            p,_=dense.run(g,n,keep,layers);errors.append(float(np.max(abs(q-p))))
            assert errors[-1]<1.e-10
    print('Repeated checks',len(errors),'maximum error',max(errors),flush=True)
def run():
    check();items=[]
    for (law,N),r in report.groups(report.read()):
        g=Grid(r[0]['d'],r[0]['bits']);W=truth.continuous_weights(law,g)
        for x in r:
            seed=x['seed'];n=g.counts(truth.data(law,g,N,seed))
            v,l,keep=pair.spectral(g,n);beta=x['stats']['both']['beta']
            stats={}
            for name,t,angle in [('fit_1',1,beta),('fit_9',9,beta),('fit_33',33,beta),('strong_9',9,pi/4),('strong_33',33,pi/4)]:
                q=simulate(g,n,keep,[('E',pi/4),('S',angle)]*t)
                stats[name]=truth.assess(q,W)['H']
            assert abs(stats['fit_1']-x['stats']['both']['H'])<1.e-10
            items.append(dict(seed=seed,stats=stats))
        print(law,N,len(items),flush=True)
    Path('repeat.json').write_text(json.dumps(items,indent=1))
    for k in items[0]['stats']:print(k,np.mean([r['stats'][k] for r in items]))
if __name__=='__main__':run()
