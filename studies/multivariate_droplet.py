"""A normalized multivariate Droplet mixture. Only NumPy is required.

Example
    import numpy as np
    from multivariate_droplet import Droplet
    # X is a real array, one row per observation and one column per variable.
    m = Droplet(X)
    density = m.pdf(X[0])
    marginal = m.pdf([0.1], columns=[0])
    free, values, labels = m.sample(1000, given={0: 0.1}, seed=1)
    # values[:, j] is the simulated variable in column free[j].
    # Optional C is an N by q array of categorical strings.
    m = Droplet(X, C, smoothing=.04)
    joint = m.pdf(X[0], categories={0: str(C[0,0])})
    free, values, labels = m.sample(1000, given={0: 0.1},
                                     categories={0: str(C[0,0])}, seed=1)

pdf() marginalizes unspecified categorical variables and all continuous columns
not included in columns. Conditional densities are ratios of pdf() calls.
Continuous variables have support on R^d. Transform bounded variables if needed,
including the Jacobian for densities. Training values must be finite and complete.
Shape is the squared support matrix, not the covariance of a kernel draw.
The bandwidth default is a starting rule, not an optimality guarantee.
Run this file directly for numerical verification on synthetic data.
"""
from math import lgamma, log
import numpy as np


class Droplet:
    def __init__(self, X, C=None, *, shape=None, bandwidth=None,
                 smoothing=.03, ridge=1e-6):
        self.X=np.array(X,dtype=float,copy=True)
        if self.X.ndim!=2 or self.X.shape[0]<1 or self.X.shape[1]<1 or not np.isfinite(self.X).all():
            raise ValueError('X must be a finite nonempty N by d numerical matrix')
        self.n,self.d=self.X.shape
        if shape is None:
            if self.n<2 or not 0<ridge<=1:
                raise ValueError('Default shape needs at least two rows and 0 < ridge <= 1')
            x=self.X-self.X.mean(0)
            cov=x.T@x/(self.n-1)
            if np.any(np.diag(cov)<=0):
                raise ValueError('Remove constant columns or supply an explicit positive shape')
            cov=(1-ridge)*cov+ridge*np.diag(np.diag(cov))
            bw=self.n**(-1/(self.d+4)) if bandwidth is None else float(bandwidth)
            if not np.isfinite(bw) or bw<=0: raise ValueError('Invalid bandwidth')
            shape=(self.d+6)*bw**2*cov
        elif bandwidth is not None:
            raise ValueError('Use either a full shape or a scalar bandwidth')
        self.S=np.array(shape,dtype=float,copy=True)
        if (self.S.shape!=(self.d,self.d) or not np.isfinite(self.S).all()
                or not np.allclose(self.S,self.S.T)):
            raise ValueError('Shape must be a symmetric positive definite d by d matrix')
        self.S=(self.S+self.S.T)/2
        np.linalg.cholesky(self.S)
        if not 0<=smoothing<=1: raise ValueError('Categorical smoothing outside [0,1]')
        self.lam=float(smoothing)
        self.C=np.empty((self.n,0),dtype=str) if C is None else np.array(C,dtype=str,copy=True)
        if self.C.ndim!=2 or self.C.shape[0]!=self.n:
            raise ValueError('C must be a complete N by q matrix of category labels')
        self.levels=[np.unique(col) for col in self.C.T]

    def _weights(self, x, columns, categories):
        A=list(range(self.d)) if columns is None else list(columns)
        if (len(set(A))!=len(A) or
                any(not isinstance(j,(int,np.integer)) or not 0<=j<self.d for j in A)):
            raise ValueError('Invalid or repeated continuous column')
        x=np.asarray(x,dtype=float)
        if x.shape!=(len(A),) or not np.isfinite(x).all():
            raise ValueError('Give exactly one finite value for each requested column')
        k=len(A); alpha=2+(self.d-k)/2
        if k:
            L=np.linalg.cholesky(self.S[np.ix_(A,A)])
            delta=np.linalg.solve(L,(x-self.X[:,A]).T)
            slack=np.maximum(0.,1-np.sum(delta*delta,axis=0))
            logc=lgamma(alpha+1+k/2)-lgamma(alpha+1)-k/2*log(np.pi)-np.log(np.diag(L)).sum()
        else:
            slack=np.ones(self.n)
            logc=0.
        with np.errstate(divide='ignore'):
            lw=alpha*np.log(slack)
            for j,label in (categories or {}).items():
                if not isinstance(j,(int,np.integer)) or not 0<=j<len(self.levels):
                    raise ValueError('Invalid categorical column')
                label=str(label)
                if label not in self.levels[j]:
                    lw[:]=-np.inf
                else:
                    lw+=np.log((1-self.lam)*(self.C[:,j]==label)+self.lam/len(self.levels[j]))
        return lw,logc,slack

    def logpdf(self, x, columns=None, categories=None):
        """Log of joint or marginal density with respect to Lebesgue/counting measure."""
        lw,logc,_=self._weights(x,columns,categories)
        return float(logc+np.logaddexp.reduce(lw)-log(self.n))

    def pdf(self, x, columns=None, categories=None):
        return float(np.exp(self.logpdf(x,columns,categories)))

    def sample(self, count, given=None, categories=None, seed=None):
        """Draw free continuous coordinates and all category labels, with fixed labels copied."""
        rng=np.random.default_rng(seed)
        given=dict(given or {}); categories=dict(categories or {})
        A=list(given); obs=list(given.values())
        lw,_,slack=self._weights(obs,A,categories)
        if not np.any(np.isfinite(lw)):
            raise ValueError('Condition has zero fitted mass or density. Check support and bandwidth.')
        w=np.exp(lw-lw.max())
        i=rng.choice(self.n,size=count,p=w/w.sum())
        free=[j for j in range(self.d) if j not in A]
        r=len(free)
        vals=self.X[i][:,free].copy()
        if r:
            scale=self.S[np.ix_(free,free)]
            if A:
                AB=self.S[np.ix_(A,free)]
                gain=np.linalg.solve(self.S[np.ix_(A,A)],AB)
                vals+=(np.asarray(obs)-self.X[i][:,A])@gain
                scale=scale-AB.T@gain
            L=np.linalg.cholesky((scale+scale.T)/2)
            v=rng.normal(size=(count,r))
            v/=np.linalg.norm(v,axis=1,keepdims=True)
            radius=np.sqrt(slack[i]*rng.beta(r/2,3,size=count))
            vals+=(v@L.T)*radius[:,None]
        labs=self.C[i].copy()
        for j,levels in enumerate(self.levels):
            if j in categories:
                labs[:,j]=str(categories[j])
            else:
                flip=rng.random(count)<self.lam
                labs[flip,j]=rng.choice(levels,size=int(flip.sum()))
        return free,vals,labs


    def score_state_check(self, x, columns=None, categories=None, powers=(0,1,2,4,8)):
        """Small classical validation of a possible coherent density query.

        Returns (density_scale, a, [(power, exact_flag_probability), ...]).
        self.pdf(x, ...) is scale * a. Simulates a state over N rows x two
        flag levels explicitly. This costs O(N) resources per iteration and
        gives no speedup. A physical algorithm would require reversible access
        to the rows, reversible score arithmetic, controlled rotations and
        the inverses of those operations. No outcome must be postselected.
        """
        lw,logc,_=self._weights(x,columns,categories)
        q=np.exp(lw)
        base=np.stack((np.sqrt(1-q),np.sqrt(q)),axis=1)/np.sqrt(self.n)
        state=base.copy()
        a=float(q.mean())
        angle=np.arcsin(np.sqrt(a))
        keep=set(powers)
        if not keep or any(not isinstance(k,(int,np.integer)) or k<0 for k in keep):
            raise ValueError('powers must be nonnegative integers')
        results=[]
        for k in range(max(keep)+1):
            if k in keep:
                measured=float(state[:,1]@state[:,1])
                expected=float(np.sin((2*k+1)*angle)**2)
                if abs(measured-expected)>1e-10 or abs(np.sum(state**2)-1)>1e-10:
                    raise ArithmeticError('Amplitude check failed')
                results.append((k,measured))
            if k==max(keep):
                break
            state[:,1]*=-1
            state=2*np.sum(base*state)*base-state
        return float(np.exp(logc)),a,results


def check():
    # Nonlinear association with both conditional modes present.
    rng=np.random.default_rng(2361)
    u=rng.uniform(-1,1,1500)
    group=rng.choice([-1,1],len(u))
    y=group*(1+u*u)+rng.normal(scale=.09,size=len(u))
    X=np.column_stack((u,y))
    C=np.where(group[:,None]>0,'upper','lower')
    m=Droplet(X,C,bandwidth=.15,smoothing=.04)
    assert abs(m.pdf([],columns=[])-1)<1e-12
    assert abs(sum(m.pdf([],columns=[],categories={0:c}) for c in ['upper','lower'])-1)<1e-12
    # Numerically integrate Y out of the full joint density, summing categories.
    # A small reference mixture avoids large arrays. Use general non-diagonal scale.
    t=Droplet([[.2,.5],[-.4,-.2],[.3,-.4]],[['A'],['B'],['B']],
              shape=[[1.,.4],[.4,.75]],smoothing=.08)
    grid=np.linspace(-2,2,10001)
    inv=np.linalg.inv(t.S)
    delta=np.array([np.full_like(grid,.1),grid]).T[:,None,:]-t.X
    R=np.einsum('...i,ij,...j->...',delta,inv,delta)
    joint=3/np.pi/np.sqrt(np.linalg.det(t.S))*np.maximum(0,1-R)**2
    probs=(1-t.lam)*(t.C[:,0]=='A')+t.lam/2
    integ=np.trapezoid if hasattr(np,'trapezoid') else np.trapz
    err=abs(integ((joint*probs).mean(1),grid)-t.pdf([.1],columns=[0],categories={0:'A'}))
    assert err<1e-9
    for j in (2200,4000,5100,6800):
        assert abs(t.pdf([.1,grid[j]],categories={0:'A'})-(joint[j]*probs).mean())<1e-12
    print('Mixed 2D marginal integration absolute discrepancy %.3g'%err)
    one=Droplet([[0.,0.]],shape=[[1.,.4],[.4,.75]])
    _,v,_=one.sample(80000,given={0:.5},seed=2)
    tv=(1-.5**2)*(.75-.4**2)/7
    assert abs(v.mean()-.2)<.004 and abs(v.var()-tv)<.002
    print('Conditional mean %.5f vs .20000; variance %.5f vs %.5f'%(v.mean(),v.var(),tv))
    _,v,_=m.sample(30000,given={0:.5},seed=31)
    _,u1,_=m.sample(30000,given={0:.5},categories={0:'upper'},seed=32)
    print('2D example: P(Y>0 | X=.5) %.4f; adding upper label %.4f'%
          ((v>0).mean(),(u1>0).mean()))
    assert .35<(v>0).mean()<.65 and (u1>0).mean()>.9
    # A 6D dataset with a curved relationship and two categorical features.
    V=rng.normal(size=(500,6))
    V[:,5]=V[:,1]**2+.35*V[:,3]+rng.normal(0,.12,500)
    cats=np.column_stack([np.where(V[:,5]<1,'a','b'),np.where(V[:,0]>0,'c','d')])
    k=Droplet(V,cats)
    free,draws,labels=k.sample(2500,{1:.75,3:.4},{1:'c'},seed=4)
    assert free==[0,2,4,5] and draws.shape==(2500,4) and np.isfinite(draws).all()
    assert np.all(labels[:,1]=='c')
    assert np.isclose(k.pdf([.75,.4],[1,3]),sum(
        k.pdf([.75,.4],[1,3],{0:i,1:j}) for i in ['a','b'] for j in ['c','d']))
    try: k.sample(1,given={1:1e9})
    except ValueError: pass
    else: raise AssertionError('Missing support check')
    print('6 numerical variables plus 2 categorical columns: all checks passed.')
    scale,a,probs=k.score_state_check([.75,.4],[1,3],{1:'c'})
    assert np.isclose(scale*a,k.pdf([.75,.4],[1,3],{1:'c'}))
    print('Ideal amplitude check: scale %.6g, one-shot flag probability %.6g'%(scale,a))
    print('Power, flag probability:',probs)

if __name__=='__main__':
    check()
