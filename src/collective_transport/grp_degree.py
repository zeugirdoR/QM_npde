"""Exact collective-degree witnesses for an iid two-atom law.
Python integer numerators are stored in dtype=object. No floating threshold
is used to decide if a leading coefficient vanishes."""
import os
for k in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS"):
    os.environ[k]="1"
from pathlib import Path
import numpy as np
import json,sys,math
from fractions import Fraction
from functools import lru_cache

def order(g):
    return list(range(g-1))+list(range(g-2,-1,-1))

def exact_matrices(g):
    # cos(a/2)=4/5 and sin(a/2)=3/5
    L=np.eye(g,dtype=object)
    full=np.eye(g,dtype=object)
    den=1
    for i in order(g):
        x,y=L[i:i+2].copy()
        L*=5
        L[i],L[i+1]=4*x+3*y,-3*x+4*y
        x,y=full[i:i+2].copy()
        full*=25
        full[i],full[i+1]=16*x+9*y,9*x+16*y
        den*=5
    M=den*den
    assert np.array_equal(L.T@L,M*np.eye(g,dtype=object))
    mid=L*L
    assert all(v!=0 for v in L.ravel())
    return L,mid.T@mid,full.T@full,M

def exact_one(g,h,brute=False):
    L,R,Z,M=exact_matrices(g)
    scale=M**6
    diag=np.arange(g)
    totals=[0,0,0];sums=[0,0,0]
    by_weight=[0]*(g+1)
    errors=[0.,0.,0.];direct=0
    # The complement flags give D_r(1-x)=1-D_r(x) for all three kernels.
    # Sum every flag independently, with no reliance on this symmetry.
    for word in range(1<<g):
        x=np.asarray([(word>>i)&1 for i in range(g)],dtype=object)
        C=(L*x)@L.T
        v=C.diagonal()
        A=M*M-M*(v[:,None]+v[None,:])+2*(v[:,None]*v[None,:]-C*C)
        B=M*(v[None,:]-v[:,None])
        A[diag,diag]=M*M
        D=((L.T@(C*(A*A-B*B)))*L.T).sum(1)
        Dmid=(R@x)*(M**4)
        Dfull=(Z@x)*(M**4)
        w=word.bit_count()
        sign=(-1)**(g-w)
        vals=[D,Dmid,Dfull]
        for j,arr in enumerate(vals):
            assert sum(arr)==scale*w
            assert min(arr)>=0 and max(arr)<=scale
            if 0<w<g:assert min(arr)>0 and max(arr)<scale
            moment=sum(a**h for a in arr)
            assert type(moment) is int
            totals[j]+=sign*moment
            sums[j]+=moment
            if not j:by_weight[w]+=moment
        if brute:
            obs=direct_fock(g,h,word)
            direct+=1
            for j,arr in enumerate(vals):
                err=max(abs(np.asarray([float(i/scale)**h for i in arr])-obs[j]))
                errors[j]=float(max(errors[j],err))
    den=g*scale**h
    exact=[Fraction(a,den) for a in totals]
    assert exact[0]!=0
    if g>h:assert exact[1]==exact[2]==0
    else:assert exact[1]>0 and exact[2]>0
    out=dict(g=g,h=h,m=3*h,qubits=g*3*h,direct=direct,max_error=errors,
        numer=str(exact[0].numerator),denom=str(exact[0].denominator),
        coeff=[float(v) for v in exact],
        minimax=float(abs(exact[0])/2**(2*g-1)),
        midprob=[float(Fraction(v,den*2**g)) for v in sums],
        conditional=[float(Fraction(v,den*math.comb(g,j))) for j,v in enumerate(by_weight)])
    assert max(errors)<1.e-11
    return out

@lru_cache(None)
def fock(g,w):
    z=np.array([i for i in range(1<<g) if i.bit_count()==w])
    V=np.eye(len(z));W=V.copy()
    for i in order(g):
        a=np.flatnonzero(((z>>i)&3)==2)
        b=np.searchsorted(z,z[a]^(3<<i))
        V[a],V[b]=.8*V[a]-.6*V[b],.6*V[a]+.8*V[b]
        W[a],W[b]=.64*W[a]+.36*W[b],.36*W[a]+.64*W[b]
    return z,V,W

def direct_fock(g,h,word):
    # Independent direct evolution over all 3h columns in their actual charge sectors.
    w=word.bit_count()
    z,V,W=fock(g,w)
    m=3*h;N=len(z);sh=(N,)*m;label=np.searchsorted(z,word)
    v=np.array([1.]);zeta=np.array([1.]);classical=np.array([1.])
    for _ in range(m):
        v=np.kron(v,V[:,label]);classical=np.kron(classical,W[:,label])
    v=v.reshape(sh).astype(complex)
    deph=(abs(v)**2).copy()
    classical=classical.reshape(sh)
    plevel=np.array([1,1j,-1,-1j])
    phase=plevel[np.array([int(k).bit_count()%4 for k in (z[:,None]&z[None,:]).ravel()])].reshape((N,N))
    for j in range(m-1):
        v*=phase.reshape((1,)*j+(N,N)+(1,)*(m-j-2))
    def reverse(arr,U):
        for j in range(m):
            arr=np.moveaxis(np.tensordot(U.T,arr,axes=(1,j)),0,j)
        return arr
    pop=[abs(reverse(v,V))**2,reverse(deph,V*V),reverse(classical,W)]
    assert max(abs(a.sum()-1) for a in pop)<1.e-11
    out=np.empty((3,g))
    for r in range(g):
        selected=np.flatnonzero((z>>r)&1)
        idx=np.ix_(*[selected if j%3==1 else np.arange(N) for j in range(m)])
        for c,a in enumerate(pop):out[c,r]=a[idx].sum()
    return out

def calculate():
    rows=[]
    for g in range(2,13):
        h=2+g%2 if g<12 else 4
        rows.append(exact_one(g,h,g<=4))
    return rows

def show(rows):
    print("a=2 atan(3/4), u=0, phi=pi/2. Exact rational coefficients. Columns are coherent, midpoint, full.")
    for row in rows:
        print("g=%d h=%d [t^g]"%(row['g'],row['h']),*["%.10g"%v for v in row['coeff']],
              "best lower-degree error=%.7g"%row['minimax'],"event at t=1/2",
              *['%.9g'%v for v in row['midprob']])
    print("Direct full-grid comparisons",sum(r['direct'] for r in rows),
          "input groups, maximum error",max(max(r['max_error']) for r in rows))
if __name__=='__main__':
    f=Path(__file__).with_suffix('.json')
    rows=json.loads(f.read_text()) if '--read' in sys.argv else calculate()
    show(rows)
    if '--save' in sys.argv:f.write_text(json.dumps(rows,indent=2))
    else:
        for u,v in zip(rows,json.loads(f.read_text()),strict=True):
            assert (u['numer'],u['denom'])==(v['numer'],v['denom'])
            assert max(abs(x-y) for x,y in zip(u['midprob'],v['midprob']))<1e-12
