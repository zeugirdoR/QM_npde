#!/usr/bin/env python3
"""Rodriguez 1997, p.6: ideal photonic pair-sum predictor and a binned extension.

Run python3 droplet_photon.py [--export FILE.json]. Requires NumPy and SciPy.
No device access. Numerical reference for small graphs; not a scalable GBS solver.
The Gaussian state convention is exp(a^dagger B a^dagger/2 + gamma^T a^dagger)|0>.
The exported displacement is the mean coherent amplitude, not gamma.
"""
import argparse
from functools import lru_cache
from math import factorial
import json
import numpy as np
from numpy.linalg import norm
from scipy.linalg import null_space
from scipy.optimize import minimize_scalar
from scipy.special import gammaln
from scipy.stats import norm as normal


def kernel(x,y,R):
    """Quadratic self-dual Droplet root as an undirected, fixed-R pair amplitude."""
    x,y=(np.asarray(z).reshape(len(z),-1) for z in (x,y))
    return np.maximum(1-((x[:,None,:]-y[None,:,:])**2).sum(axis=2)/R**2,0.)


def matching_cofactors(A,u):
    """Sum matchings on each leave-one-out graph by shared subset recursion."""
    @lru_cache(None)
    def Z(S):
        if not S: return 1.
        i,*tail=S
        return u[i]*Z(tuple(tail))+sum(A[i,j]*Z(tuple(k for k in tail if k!=j))
                                          for j in tail if A[i,j]!=0)
    return np.array([Z(tuple(j for j in range(len(A)) if j!=i)) for i in range(len(A))])


def optical_coeff(B,g,S):
    """Independent coefficient check by multiplying truncated exponential factors.
    Only square-free monomials contribute to these selected one-per-mode patterns.
    """
    a=np.zeros(1<<len(S),complex); a[0]=1
    for j,y in enumerate(S):
        for mask,w in [(1<<j,g[y])]+[((1<<j)|(1<<k),B[y,S[k]]) for k in range(j)]:
            if w:
                for z in range(len(a)-1,-1,-1):
                    if not (z & mask): a[z | mask]+=a[z]*w
    return a[-1]


def takagi(B):
    """Factor B = U diag(tanh(r)) U^T, including degeneracies and vacuum inputs."""
    m=len(B)
    d,V=np.linalg.eigh(np.block([[B.real,B.imag],[B.imag,-B.real]]))
    active=np.nonzero(d>1e-11)[0][::-1]
    U=V[:m,active]+1j*V[m:,active]
    if U.shape[1]<m: U=np.column_stack((U,null_space(U.conj().T)))
    sig=np.r_[d[active],np.zeros(m-len(active))]
    assert np.max(abs(U.conj().T@U-np.eye(m)))<2e-11
    assert np.max(abs((U*sig)@U.T-B))<2e-11 and max(sig)<1
    return U,np.arctanh(sig)


def state(B,g):
    """Physical displacement alpha solves gamma = alpha - B conjugate(alpha)."""
    m=len(B); I=np.eye(m)
    alpha=np.linalg.solve(I-B@B.conj(),g+B@g.conj())
    assert norm(alpha-B@alpha.conj()-g)<1e-10
    lg=.5*np.linalg.slogdet(I-B@B.conj().T)[1]-(alpha.conj()@g).real
    return alpha,np.exp(lg)


def program(name,A,C,u=None,gain=None):
    """Training modes first. Columns of C already include sqrt(quadrature weight)."""
    A=np.array(A,dtype=complex); C=np.array(C,dtype=complex)
    n,m=C.shape
    u=np.zeros(n) if u is None else np.asarray(u)
    assert np.allclose(A,A.T) and np.allclose(np.diag(A),0)
    W=np.block([[A,C],[C.T,np.zeros((m,m))]])
    g0=np.r_[u,np.zeros(m)].astype(complex)
    # Transpose, not conjugate transpose: the amplitudes of matchings multiply.
    amps=C.T@matching_cofactors(A,u)
    score=abs(amps)**2
    if score.sum()<1e-26: raise ValueError("zero conditional normalizer")
    def p_acc(gain):
        return state(gain*W,np.sqrt(gain)*g0)[1]*gain**(n+1)*score.sum()
    bound=1/norm(W,2)
    if gain is None:
        gain=minimize_scalar(lambda t:-p_acc(t),bounds=(1e-8*bound,.999999*bound),
                             method='bounded',options={'xatol':1e-13}).x
    assert 0<gain<bound
    B= gain*W; g=np.sqrt(gain)*g0
    alpha,pvac=state(B,g); U,r=takagi(B)
    Bcheck=(U*np.tanh(r))@U.T
    gcheck=alpha-Bcheck@alpha.conj()
    outs=np.array([optical_coeff(Bcheck,gcheck,list(range(n))+[n+q]) for q in range(m)])
    err=max(abs(outs-gain**((n+1)/2)*amps))
    assert err<1e-10
    exact=pvac*abs(outs)**2
    assert abs(exact.sum()-p_acc(gain))<1e-11
    conditional=score/score.sum()
    assert max(abs(exact/exact.sum()-conditional))<1e-10
    print(name,'p(query|accept)',np.round(conditional,7),'p_accept %.9g'%exact.sum(),
          'max amplitude error %.2g'%err)
    def pack(M):
        return {'real':M.real.tolist(),'imag':M.imag.tolist()}
    return dict(name=name,training_modes=n,query_modes=m,gain=float(gain),
                B=pack(B),squeezing_r=r.tolist(),interferometer_U=pack(U),
                gamma=pack(g),coherent_displacement_alpha=pack(alpha),
                ideal_conditional=conditional.tolist(),ideal_acceptance=float(exact.sum()))


def loss_pattern(B,modes,eta):
    """Exact independent uniform loss in a zero-mean pure Gaussian program.
    Compute the square-free PGF coefficient by Cauchy-Binet and binomial series.
    Full Fock space, including higher emissions that lose photons.
    """
    from itertools import combinations
    n=len(B); k=len(modes); idx=range(n)
    if not (0<=eta<=1 and len(set(modes))==k): raise ValueError('loss input')
    size=1<<k
    subs=np.array([[(s>>j)&1 for j in range(k)] for s in range(size)])
    D=np.zeros(size)
    for l in range(n+1):
        sets=list(combinations(idx,l))
        for J in sets:
            for I in sets:
                c=(-1)**l*abs(np.linalg.det(B[np.ix_(J,I)]))**2
                if c==0: continue
                power=np.array([int(i in I)+int(i in J) for i in modes])
                # Coefficients of prod t_i^power with t_i=(1-eta)+eta*z_i.
                order=subs.sum(axis=1)
                valid=order<=2*l
                weights=np.prod(np.where(subs,power,1),axis=1)
                D[valid]+=c*weights[valid]*eta**order[valid]*(1-eta)**(2*l-order[valid])
    def mult(x,y):
        out=np.zeros_like(x)
        for j in range(size):
            for i in range(size):
                if (i&j)==0: out[i|j]+=x[i]*y[j]
        return out
    z=D/D[0]; z[0]=0
    term=np.zeros(size); term[0]=1.
    series=term.copy()
    for j in range(1,k+1):
        term=mult(term,z)*(-.5-(j-1))/j
        series+=term
    det=np.linalg.det(np.eye(n)-B.conj().T@B).real
    return max(0.,np.sqrt(det/D[0])*series[-1])


def hardware():
    configs=[]
    # Equilateral data triangle, with two opposite tetrahedron tips as queries.
    x=np.array([[1/np.sqrt(3),0.,0.],[-1/(2*np.sqrt(3)),.5,0.],
                [-1/(2*np.sqrt(3)),-.5,0.]])
    y=np.array([[0.,0.,np.sqrt(2/3)],[0.,0.,-np.sqrt(2/3)]])
    A=kernel(x,x,np.sqrt(2))-np.eye(3)
    for deg in [0,60,90,120,180]:
        C=kernel(x,y,np.sqrt(2)).astype(complex)
        phi=np.deg2rad(deg)
        C[:,0]*=np.exp(1j*np.array([0.,phi,-phi]))
        p=program('phase %d deg'%deg,A,C,gain=.4)
        w=(1+2*np.cos(phi))**2
        assert abs(p['ideal_conditional'][0]-w/(9+w))<1e-12
        B=.4*np.block([[A,C],[C.T,np.zeros((2,2))]])
        for eta in [1.,.8]:
            pm=np.array([loss_pattern(B,[0,1,2,i],eta) for i in (3,4)])
            if eta==1:
                np.testing.assert_allclose(pm,p['ideal_acceptance']*np.array(p['ideal_conditional']),atol=2e-13)
            else:
                p['uniform_efficiency_0.8']={'acceptance':float(pm.sum()),'conditional':(pm/pm.sum()).tolist()}
                print('   80%% efficiency: p_accept %.8f, P(first | accepted) %.9f'%(pm.sum(),pm[0]/pm.sum()))
        configs.append(p)
    # Three actual positions with five query bins. Equal quadrature weights.
    X=np.array([-.5,0,.5]); Y=np.linspace(-1,1,5)
    A=kernel(X,X,1.25)-np.eye(3)
    configs.append(program('five query locations',A,kernel(X,Y,1.25)))
    # Isolated groups of three and two. Strict pairs suppress the even group.
    X=np.array([0,0,0,3,3]);Y=np.array([0,3])
    A=kernel(X,X,1)-np.eye(5); C=kernel(X,Y,1)
    p=program('strict pairs 3+2',A,C); configs.append(p)
    assert np.allclose(p['ideal_conditional'],[1.,0.])
    p=program('pairs and singles 3+2',A,C,np.ones(5)); configs.append(p)
    assert np.allclose(p['ideal_conditional'],[9/13,4/13])
    return configs


def tiled(mmax):
    """a_m=m*Z_{m-1}/Z_m computed without enormous matching counts."""
    a=np.zeros(mmax+1)
    for m in range(1,mmax+1): a[m]=m/(1+a[m-1])
    j=np.arange(mmax+1)
    assert np.all(a>=np.sqrt(j+1)-1-1e-10) and np.all(a<=np.sqrt(j)+1e-10)
    return a


def compressed_check():
    """Verify the repeated-mode generating polynomial, including Fock factorials."""
    def coeff(m):
        return sum(1/(2**k*factorial(k)*factorial(m-2*k)) for k in range(m//2+1))
    cells=np.array([3,2,1,0,4])
    W=np.array([[1,.5,.1,.0,.3],[.1,.2,.5,.3,.9],[0,.1,.4,.6,.8]])
    # Coefficient of one query photon and m_j photons in each training cell.
    d=np.array([coeff(m-1)/coeff(m) if m else 0. for m in cells])
    np.testing.assert_allclose(W@d,W@tiled(4)[cells],atol=1e-13)
    lab=np.repeat(np.arange(len(cells)),cells)
    A=(lab[:,None]==lab[None,:]).astype(float)-np.eye(len(lab))
    c=matching_cofactors(A,np.ones(len(lab)))
    amp=W[:,lab]@c
    np.testing.assert_allclose(amp/amp.sum(),W@d/(W@d).sum(),atol=1e-13)
    tiled(100000)
    print('Cell compression agrees for repeated counts and individual modes.')


def collapse_cost():
    """Best scalar gain for the complete zero-diagonal N-mode graph, N even."""
    for N in (4,6,8,12,20,40):
        loghaf=gammaln(N+1)-N/2*np.log(2)-gammaln(N/2+1)
        def logp(t):
            l=t/(N-1)
            return (2*loghaf+N*np.log(l)+.5*np.log1p(-t*t)
                    +.5*(N-1)*np.log1p(-l*l))
        fit=minimize_scalar(lambda t:-logp(t),bounds=(1e-7,1-1e-12),method='bounded')
        print('Complete graph N=%d, optimized ideal acceptance %.6g'%(N,np.exp(-fit.fun)))


def smooth_matrix(grid,edges,R):
    """Row q, column j = integral over cell j of the L1-normalized root packet."""
    t=np.clip((edges[None,:]-grid[:,None])/R,-1,1)
    return np.maximum(0.,np.diff(.75*(t-t**3/3),axis=1))


def cell_filter(J,R,delta):
    """Exact L2 projection of normalized compact packet convolution onto equal bins."""
    def F(u):
        x=np.clip(u,-1,1)
        return 3/16+x/2+3*x*x/8-x**4/16+np.maximum(u-1,0.)
    i=np.arange(J)
    s=delta/R
    x=abs(i[:,None]-i)*s
    return np.where(x>=1+s,0.,np.maximum(0.,(F(x+s)-2*F(x)+F(x-s))/s))


def single_photon():
    """Two banks of eight ports. A passive orthogonal mesh with no multiphoton herald."""
    counts=np.array([2,9,21,6,0,8,13,5])
    J=len(counts); R=1.8; delta=1.
    a=tiled(counts.max())[counts]; a/=norm(a)
    T=cell_filter(J,R,delta)
    mu,V=np.linalg.eigh(T)
    assert max(abs(mu))<=1+1e-13
    L=(V*np.sqrt(np.maximum(0.,1-mu*mu)))@V.T
    O=np.block([[T,L],[-L,T]])
    np.testing.assert_allclose(O.T@O,np.eye(2*J),atol=1e-13)
    # A first Householder mesh prepares the normalized training vector from port 0.
    v=np.eye(J)[0]-a
    H=np.eye(J)-2*np.outer(v,v)/(v@v)
    Hfull=np.eye(2*J); Hfull[:J,:J]=H
    U=O@Hfull
    np.testing.assert_allclose(U.T@U,np.eye(2*J),atol=1e-13)
    np.testing.assert_allclose(U[:J,0],T@a,atol=1e-13)
    p=U[:J,0]**2
    print('Single photon: 8 cells, 16 ports, ideal success',p.sum(),'output',np.round(p/p.sum(),5))
    return dict(counts=counts.tolist(),R=R,delta=delta,input_port=0,accepted_ports=list(range(J)),
                combined_passive_unitary=U.tolist(),ideal_acceptance=float(p.sum()),conditional=(p/p.sum()).tolist())


def benchmark():
    """Illustration only. Common smoothing operator and fixed rules, no tuning."""
    rng=np.random.default_rng(9712041)
    grid=(np.arange(2048)+.5)*16/2048-8
    f=.5*normal.pdf(grid,-1,.5)+.5*normal.pdf(grid,1,1)
    target=f/f.sum()
    for n in [128,512,2048,8192]:
        J=round(4*np.sqrt(n)); R=1.6*n**(-.2)
        edges=np.linspace(-8,8,J+1)
        cdf=.5*normal.cdf(edges,-1,.5)+.5*normal.cdf(edges,1,1)
        probs=np.diff(cdf);probs/=probs.sum()
        counts=rng.multinomial(n,probs,size=200)
        T=smooth_matrix(grid,edges,R)
        def tv(x):
            return .5*np.abs(x/x.sum(axis=1)[:,None]-target).sum(axis=1)
        a=tiled(counts.max())[counts]
        base=tv(counts@T.T)
        born=tv((a@T.T)**2)
        naive=tv((counts@T.T)**2)
        TT=cell_filter(J,R,16/J)
        smooth=a@TT.T
        eff=(smooth**2).sum(axis=1)/(a**2).sum(axis=1)
        assert np.min(eff)>0 and np.max(eff)<=1+1e-12
        coarse=smooth**2
        bt=.5*np.abs(coarse/coarse.sum(axis=1)[:,None]-probs).sum(axis=1)
        print('Projected cell detection: mean success %.6f, cell TV %.6f'%(eff.mean(),bt.mean()))
        out=[(np.mean(v),np.std(v,ddof=1)/np.sqrt(len(v))) for v in (base,born,naive)]
        print('n=%d J=%d mean TV (MC standard error): classical | singles+pairs | naive square'% (n,J),
              ' '.join('%.5f (%.5f)'%(mu,se) for mu,se in out))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--export',help='Optional output JSON for ideal device programs')
    args=parser.parse_args()
    cfg=hardware()
    passive=single_photon()
    if args.export:
        with open(args.export,'w',encoding='utf8') as out:
            json.dump(dict(convention='B=U diag(tanh(r)) U^T; displace output by alpha; training ports first, one photon per training port, one total across queries',programs=cfg,single_photon=passive),out,indent=2)
    compressed_check()
    collapse_cost()
    benchmark()
