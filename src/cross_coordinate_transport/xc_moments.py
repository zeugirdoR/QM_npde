"""Exact low-order readout from a Givens echo with one central phase sheet.

No gate interpreter, MPS, simulator library or measured-state reconstruction is used.
Run directly for small independent checks. The full-state function exists only as a
small reference for checking the polynomial-size determinant algorithm.
"""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[key]='1'
import numpy as np
from itertools import combinations
import math, json, sys
from pathlib import Path

def chain(d,b):
    return [(j%d)*b+j//d for j in range(b*d)]

def word(x,xp,d,b):
    return sum((((x>>j)&1)+2*((xp>>j)&1))<<(2*k) for k,j in enumerate(chain(d,b)))

def schedule(d,b,L,a,kappa=1.,u=0.):
    for ell in range(L):
        for i in range(ell%2,2*d*b-1,2):
            t=a*(kappa if ell%2 else 1.) * 2.**(-u*((i//2)//d))*(1+.35*math.sin(ell*(i+1)))
            yield i,math.cos(t),math.sin(t)

def forward(d,b,L,a,kappa=1.,u=0.):
    """Single-particle orthogonal matrix in chain order."""
    G=np.eye(2*d*b)
    for i,c,s in schedule(d,b,L,a,kappa,u):
        # Reversing the order |01>, |10> to put the left orbital first.
        l,r=G[i:i+2].copy()
        G[i]=c*l+s*r
        G[i+1]=c*r-s*l
    return G

def projector(G,w):
    V=G[:,[(w>>i)&1==1 for i in range(len(G))]]
    return V@V.T

def phase_edges(I):
    return sum(b-a==1 for a,b in zip(I,I[1:]))

def phase_fields(n,I,J):
    """Residual phase at sites outside I and J, conditioned on a hop J -> I."""
    field={}
    for group,sign in ((J,1),(I,-1)):
        for j in group:
            for k in (j-1,j+1):
                if 0<=k<n and k not in I and k not in J:
                    field[k]=field.get(k,0)+sign
    return {k:v for k,v in field.items() if v}

def phase_moment(P,I,J,phi):
    """Post-interaction <a^dagger_I a_J> in ascending I and reverse J order."""
    if I==J:return np.linalg.det(P[np.ix_(I,J)])
    h=phase_fields(len(P),I,J);neigh=tuple(h);k=len(I)
    B=P[np.ix_(I+neigh,J+neigh)].astype(complex)
    if neigh:
        B[k:] *= np.expm1(1j*phi*np.array(list(h.values())))[:,None]
        B[k:,k:] += np.eye(len(neigh))
    return np.exp(1j*phi*(phase_edges(J)-phase_edges(I)))*np.linalg.det(B)

def marginal(G,w,T,phi,eps=0.):
    """Exact probability that a fixed set T of output sites are all occupied."""
    if not T:return 1.
    T=tuple(sorted(T));k=len(T);P=projector(G,w)
    I=list(combinations(range(len(G)),k))
    f=np.linalg.det(G[np.array(I)[:,:,None],np.array(T)[None,None,:]])
    active=np.flatnonzero(abs(f)>eps)
    value=0.
    for i in active:
        value+= f[i]**2 * phase_moment(P,I[i],I[i],phi)
    for i,j in combinations(active,2):
        value+=2*f[i]*f[j]*phase_moment(P,I[i],I[j],phi).real
    return float(value)

def state(w,d,b,L,a,kappa,u,phi):
    """Direct state only for the small checks, amplitudes by increasing bit index."""
    n=2*d*b;D=1<<n
    v=np.zeros(D,dtype=complex);v[w]=1.
    gates=list(schedule(d,b,L,a,kappa,u))
    def rotate(i,c,s):
        t=v.reshape(-1,4,1<<i)
        l,r=t[:,1].copy(),t[:,2].copy()
        t[:,1],t[:,2]=c*l+s*r,c*r-s*l
    for i,c,s in gates:rotate(i,c,s)
    v*=np.exp(1j*phi*np.array([(j&(j>>1)).bit_count() for j in range(D)]))
    for i,c,s in reversed(gates):rotate(i,c,-s)
    return v

def probability(v,T):
    idx=np.arange(len(v));mask=sum(1<<i for i in T)
    return float(np.sum(abs(v[(idx&mask)==mask])**2))

def plucker(v):
    # e_0 wedge e_1, e_2 wedge e_3, e_0 wedge e_2, e_1 wedge e_3, etc.
    return float(abs(v[3]*v[12]-v[5]*v[10]+v[9]*v[6]))

def mobius_order(g):
    """Unique multilinear expansion of a function of the input occupations."""
    z=np.asarray(g,dtype=float).copy()
    for i in range(len(z).bit_length()-1):
        a=z.reshape(-1,2,1<<i)
        a[:,1]-=a[:,0]
    return [float(np.max(abs(z[[v for v in range(len(z)) if v.bit_count()==k]]))) for k in range(len(z).bit_length())]

def check():
    rng=np.random.default_rng(430019915)
    worst=0.;counter=0
    for d,b in ((2,1),(3,1),(2,2),(5,1),(3,2)):
        m=d*b
        for L in (2,2*m):
            for phi in (np.pi/2,np.pi,.321):
                a,k,u=rng.uniform(.25,1.2),rng.uniform(.25,1.25),float(rng.choice([0.,1.,2.]))
                x,xp=map(int,rng.integers(1<<m,size=2));w=word(x,xp,d,b)
                G=forward(d,b,L,a,k,u);v=state(w,d,b,L,a,k,u,phi)
                for T in [(0,), (2*(m-1),),(0,2)]+([(0,2,4)] if m==3 else []):
                    q=marginal(G,w,T,phi)
                    worst=max(worst,abs(q-probability(v,T)));counter+=1
    assert worst<5e-12
    print('Determinant comparisons',counter,'maximum error',worst)
    witness=[]
    for x,xp in [(3,0),(1,2)]:
        w=word(x,xp,2,1)
        for phi in (0.,np.pi/2,np.pi):
            v=state(w,2,1,2,np.pi/4,1.,0.,phi)
            val=plucker(v)
            witness.append(dict(x=x,xp=xp,phi=phi,residual=val))
            print('Slater residual at x,xp,phase',x,xp,phi,val)
            assert (val>1.e-3 if phi else val<1.e-12)
    mob=[]
    for phi in (np.pi/2,np.pi):
        args=(4,1,8,.73,.94,0.)
        f=[probability(state(x,*args,phi),(2,)) for x in range(256)]
        z=mobius_order(f)
        print('Input polynomial coefficients, phase',phi,z)
        assert z[5]>1e-4 and max(z[6:])<2.e-12
        mob.append(dict(phi=phi,max_coefficient_by_degree=z))
    return dict(checks=counter,worst_error=worst,slater=witness,polynomial=mob)

if __name__=='__main__':
    path=Path(__file__).with_suffix('.json')
    if '--read' in sys.argv:print(path.read_text())
    else:
        cur=check()
        if '--save' in sys.argv:path.write_text(json.dumps(cur,indent=1))
        else:
            old=json.loads(path.read_text())
            assert old['checks']==cur['checks']
            for a,b in zip(cur['slater'],old['slater'],strict=True):
                assert abs(a['residual']-b['residual'])<1.e-11
            for a,b in zip(cur['polynomial'],old['polynomial'],strict=True):
                np.testing.assert_allclose(a['max_coefficient_by_degree'],b['max_coefficient_by_degree'],atol=1.e-10)
