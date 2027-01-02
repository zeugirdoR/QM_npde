"""Exploratory posterior action for mean (unsquared) Hellinger distance.

Calls median(counts) on an N-by-8 array of independent computational-basis
counts. No hidden graph, labels, parameters or hardware measurements enter.
Uses the same per-source prior as classic.bayes. See README.md for numerical
scope, diagnostics and caveats. Requires NumPy and SciPy.
"""
import numpy as np
from scipy.special import ndtri
from scipy.stats import qmc

_BITS = (np.arange(8)[:,None] >> np.arange(3)) & 1
_CENTER = np.array([1.50, 1.57, 1.50])
# First entry is the null. Each edge has separate plus and minus components.
_MODELS = ((None, 0), ((0,1), 1), ((0,1), -1), ((1,2), 1), ((1,2), -1))


def _posterior(x, order):
    """Gauss-Legendre masses and angle moments for a Gaussian proposal."""
    u,w = np.polynomial.legendre.leggauss(order)
    w *= np.cos(.5*np.pi*u)**2
    def integ(table, root, weight, coords):
        logp = 2.*np.log(root)
        t = np.einsum('bi,ki->bk',table,logp) + np.log(weight)
        hi = t.max(1)
        np.subtract(t,hi[:,None],out=t)
        np.exp(t,out=t)
        den = t.sum(1)
        t /= den[:,None]
        m = np.einsum('nk,kd->nd',t,coords)
        second = np.einsum('nk,kij->nij',t,coords[:,:,None]*coords[:,None,:])
        return hi+np.log(den), m, second-m[:,:,None]*m[:,None,:], np.einsum('nk,kd->nd',t,root)
    one=[]
    for i,center in enumerate(_CENTER):
        alpha=center+.20*u
        table=x @ np.eye(2)[_BITS[:,i]]
        root=np.column_stack((np.cos(.5*alpha),np.sin(.5*alpha)))
        one.append(integ(table,root,w,alpha[:,None]))
    all_modes=[]
    for edge,sign in _MODELS:
        dim=3+int(edge is not None)
        m=np.zeros((len(x),dim));cov=np.zeros((len(x),dim,dim))
        z=np.zeros(len(x));mu=np.ones_like(x,dtype=float)
        for b,(logev,m1,cov1,mu1) in enumerate(one):
            if edge is not None and b==edge[0]: continue
            m[:,b]=m1[:,0];cov[:,b,b]=cov1[:,0,0];z+=logev
            mu *= mu1[:,_BITS[:,b]]
        if edge is not None:
            i,j=edge
            idx=_BITS[:,i]+2*_BITS[:,j]
            table=x @ np.eye(4)[idx]
            alpha,theta=np.meshgrid(_CENTER[i]+.20*u,sign*.22+.08*u,indexing='ij')
            a,b=(.5*alpha+theta).ravel(),(.5*alpha-theta).ravel()
            root=np.column_stack((np.cos(a),np.sin(a),np.cos(b),np.sin(b)))
            logev,m2,cov2,mu2=integ(table,root,np.outer(w,w).ravel(),np.column_stack((alpha.ravel(),theta.ravel())))
            m[:,[i,3]]=m2
            cov[:,i,i]=cov2[:,0,0];cov[:,3,3]=cov2[:,1,1]
            cov[:,i,3]=cov[:,3,i]=cov2[:,0,1]
            z+=logev-np.log(2.)
            mu *= mu2[:,idx]
        all_modes.append((z,m,cov,mu))
    z=np.column_stack([r[0] for r in all_modes])
    weights=np.exp(z-z.max(1,keepdims=True))
    weights/=weights.sum(1,keepdims=True)
    post=np.einsum('nm,nmi->ni',weights,np.stack([r[3] for r in all_modes],axis=1))
    return weights, all_modes, post/np.linalg.norm(post,axis=1,keepdims=True)


def _nodes(power,seed):
    # 2**power total points with exact antithetic partners. The first three
    # coordinates are a Sobol projection for the null's three angles.
    points=qmc.Sobol(d=4,scramble=True,seed=seed).random_base2(power-1)
    z=ndtri(np.clip(points,1.e-15,1.-1.e-15))
    return np.vstack((z,-z))


def _sample(row, m, cov, model, normal):
    """Importance quadrature in original parameter coordinates."""
    edge,sgn=model
    z=normal[:,:len(m)]
    # Propose at the exact quadrature posterior mean and covariance, NOT the
    # true source. The proposal is reweighted by likelihood times prior / q.
    chol=np.linalg.cholesky(cov+1.e-16*np.eye(len(m)))
    pars=m+np.einsum('ni,ji->nj',z,chol)
    center=_CENTER if edge is None else np.r_[_CENTER,sgn*.22]
    width=np.array([.20,.20,.20,.08])[:len(m)]
    u=(pars-center)/width
    keep=(np.abs(u)<1.).all(1)
    # Outside support the importance integrand is identically zero.
    u=u[keep];pars=pars[keep];z=z[keep]
    if len(z)==0:raise ArithmeticError('Importance nodes miss the prior support')
    base=np.stack((np.cos(.5*pars[:,:3]),np.sin(.5*pars[:,:3])),axis=0)
    amp=np.ones((len(z),8))
    for b in range(3):
        if edge is not None and b==edge[0]:
            a=.5*pars[:,b]+pars[:,3]
            c=.5*pars[:,b]-pars[:,3]
            pair=np.stack((np.cos(a),np.sin(a),np.cos(c),np.sin(c)))
            amp *= pair[_BITS[:,b]+2*_BITS[:,edge[1]]].T
        else:
            amp *= base[_BITS[:,b],:,b].T
    l=2.*np.einsum('ni,i->n',np.log(amp),row)
    l+=2.*np.log(np.cos(.5*np.pi*u)).sum(1)+.5*np.einsum('ni,ni->n',z,z)
    weight=np.exp(l-l.max())
    weight/=weight.sum()
    ess=1./np.dot(weight,weight)
    return amp,weight,ess


def _median_one(row,i,weights,all_modes,initial,normal,cutoff=1.e-14):
    samples=[];ws=[];eff=[]
    for j,model in enumerate(_MODELS):
        if weights[i,j] < cutoff:continue
        _,mean,cov,_=all_modes[j]
        amp,w,ess=_sample(row,mean[i],cov[i],model,normal)
        samples.append(amp)
        ws.append(weights[i,j]*w)
        eff.append(ess/len(normal))
    w=np.concatenate(ws);w/=w.sum()
    amp=np.concatenate(samples)
    def distances(u):
        dif=amp-u
        return np.sqrt(np.einsum('ni,ni->n',dif,dif))
    y=initial.copy()
    d=distances(y)
    initial_risk=w@d/np.sqrt(2.)
    for it in range(80):
        # Unit-sphere Weiszfeld update, minimizing a touching quadratic
        # upper bound on weighted sum of Euclidean distances.
        iv=w/np.maximum(d,1.e-15)
        t=np.einsum('n,ni->i',iv,amp)
        t/=np.linalg.norm(t)
        residual=np.linalg.norm(t-y)
        y=t;d=distances(y)
        if residual<=2.e-12:break
    final_risk=w@d/np.sqrt(2.)
    if residual>2.e-10 or final_risk>initial_risk+2.e-13:
        raise ArithmeticError('Median solver did not converge')
    if min(eff) < .02:raise ArithmeticError('Very low effective quadrature weight')
    return y,[it+1,residual,min(eff),initial_risk,final_risk]


def median(counts, *, power=12, seed=117283, order=112, diagnostics=False):
    """Return N-by-8 nonnegative unit roots for the posterior mean-H fit.

    Defaults give a fixed 4,096-node rule per numerically relevant component.
    diagnostics=True additionally returns rows of iterations, terminal step,
    min component ESS fraction, mean H at H² action and mean H at H action.
    """
    x=np.asarray(counts,dtype=float)
    if x.ndim!=2 or x.shape[1]!=8 or not np.isfinite(x).all() or x.min()<0 or x.sum(1).min()<=0:
        raise ValueError('Nonnegative N-by-8 counts with positive totals required')
    normal=_nodes(power,seed)
    y=np.empty_like(x);report=np.empty((len(x),5))
    for lo in range(0,len(x),64):
        batch=x[lo:lo+64]
        w,modes,mu=_posterior(batch,order)
        for i,row in enumerate(batch):
            y[lo+i],report[lo+i]=_median_one(row,i,w,modes,mu[i],normal)
    return (y, report) if diagnostics else y
