"""Reproducible checks, including a two-band response example."""
import numpy as np
from scipy.integrate import quad
from droplet_inference import Droplet, OutsideSupport, PredictiveSet
from prediction import predict

def check():
    rng=np.random.default_rng(356)
    X=rng.normal(size=(150,4))
    X[:,3]+=.7*X[:,0]
    C=np.column_stack([np.where(X[:,0]<0,'A','B'),np.where(X[:,2]<0,'c','d')])
    m=Droplet(X,C,bandwidth=.64)
    c=m.condition({3:.25,0:-.15},{0:'A'})
    assert c.free==[1,2]
    assert abs(sum(c.probabilities(1).values())-1)<1e-12
    assert abs(c.probabilities(1)['c']-np.exp(c.logpdf(categories={1:'c'})))<1e-12
    assert c.probabilities(0)=={'A':1.,'B':0.}
    _,vals,labels=c.sample(100000,seed=45)
    assert np.max(abs(c.mean-vals.mean(0)))<.016
    assert np.max(abs(c.cov-np.cov(vals.T)))<.024
    assert abs(c.probabilities(1)['d']-(labels[:,1]=='d').mean())<.007
    assert abs(c.cdf(2,.14)-(vals[:,1]<=.14).mean())<.006
    for q in [.01,.1,.5,.99]:
        assert abs(c.cdf(2,c.quantile(2,q))-q)<1e-12
    assert abs(quad(lambda x: np.exp(c.logpdf({2:x})),-8,.14,
                    epsabs=1e-8,limit=400)[0]-c.cdf(2,.14))<2e-7
    for cols in ([1,2,3,0],[3,0]):
        x=rng.normal(size=len(cols))*.2
        for use_log in [False,True]:
            fn=m.logpdf if use_log else m.pdf
            grad=m.gradient(x,cols,{1:'c'},log_density=use_log)
            eps=1e-5
            ref=[(fn(x+d,cols,{1:'c'})-fn(x-d,cols,{1:'c'}))/(2*eps)
                 for d in np.eye(len(x))*eps]
            assert np.allclose(grad,ref,rtol=2e-7,atol=1e-9)
    assert not m.gradient([1e6],columns=[0]).any()
    try: m.condition({0:1e6})
    except OutsideSupport: pass
    else: raise AssertionError('Missing support warning')
    # Verify vectorized predictions against the joint KDE for both geometries.
    for mix in (0.,.8):
        for cls in (False,True):
            Q=X[:7,:3]
            y=C[:,0] if cls else X[:,-1]
            pred,levels,empty=predict(X[:,:3],y,Q,categorical=cls,bandwidth=.67,correlation=mix)
            V=X[:,:3] if cls else X
            cov=np.cov(V.T)
            shape=(V.shape[1]+6)*.67**2*((1-mix)*np.diag(np.diag(cov))+mix*cov)
            ref=Droplet(V,C[:,:1] if cls else None,shape=shape,smoothing=0)
            for i,row in enumerate(Q):
                cond=ref.condition(dict(enumerate(row)))
                expected=[cond.probabilities(0)[l] for l in levels] if cls else cond.mean[0]
                assert not empty[i] and np.allclose(expected,pred[i])
    print("Moments, CDF, quantiles, gradients, categorical probabilities and predictor checks passed.")

def bands():
    rng=np.random.default_rng(19247)
    p=3
    def draw(n):
        X=rng.uniform(-1,1,(n,p))
        y=2*rng.choice([-1.,1.],n)+.05*np.sin(np.pi*X[:,0]*X[:,1]) + rng.uniform(-.05,.05,n)
        return np.column_stack([X,y])
    train,cal,test=draw(80),draw(399),draw(4000)
    assert np.min(train[:,-1])<0<np.max(train[:,-1])
    m=Droplet(train,shape=np.diag([16*p]*p+[.3**2]))
    region=PredictiveSet(m,cal,alpha=.1)
    assert region.threshold>0
    covered=np.array([region.contains(t[:-1],t[-1]) for t in test])
    # Test interval recovery and its agreement with direct density scores.
    lengths=[]
    for t in test[:100]:
        x=t[:-1]
        ranges=region.ranges(x)
        lengths.append(sum(b-a for a,b in ranges))
        assert lengths[-1]<=1.6+1e-10
        y=np.r_[np.linspace(-2.5,2.5,701),t[-1]]
        loc,rad,peak=region._components(x)
        s=np.maximum(0.,1-((y[:,None]-loc)/rad)**2)**2@peak
        membership=np.array([any(a<=yi<=b for a,b in ranges) for yi in y])
        assert np.all((s>=region.threshold)==membership)
        assert np.isclose(region.score(x,t[-1]),np.exp(m.condition(dict(enumerate(x))).logpdf({p:t[-1]})))
    x=np.zeros(p)
    print('Threshold:',region.threshold,'Coverage:',covered.mean(),'Mean length (first 100):',np.mean(lengths))
    print('Ranges at zero:',region.ranges(x))
    assert not region.contains(x,0.)
    uninformative=PredictiveSet(m,cal[:3],alpha=.1)
    assert uninformative.ranges(x)==[(-np.inf,np.inf)]
    assert not region.contains(np.full(p,1e5),0)
    assert region.ranges(np.full(p,1e5))==[]
if __name__=='__main__':
    check()
    bands()
