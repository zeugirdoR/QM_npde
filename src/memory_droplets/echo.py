"""Protected Walsh correlations. All learning is complete before the first circuit gate."""
import numpy as np
from math import sqrt,log
from roots import Grid,fwht
import sectors as st,study as sc,model,live

def kernel(rows,m):
    """Independent basis of binary shifts orthogonal to the selected masks."""
    pivots={}
    for raw in rows:
        a=int(raw)
        while a:
            bit=a.bit_length()-1
            if bit in pivots:a^=pivots[bit]
            else:pivots[bit]=a;break
        if len(pivots)==m:return []
    shifts=[]
    for bit in range(m):
        if bit in pivots:continue
        h=1<<bit
        for j,row in sorted(pivots.items()):
            if (row&h).bit_count()%2:h|=1<<j
        shifts.append(h)
    return shifts

def cutoff(D,n,delta=.05):return sqrt(2*log(2*(D-1)/delta)/n)
def shifts_of(emp,n,level=1.,delta=.05):
    D=emp.size;m=D.bit_length()-1
    coeff=fwht(emp)
    keep=np.flatnonzero(abs(coeff)>level*cutoff(D,n,delta))
    return kernel(keep,m)
def mix(p,shifts,t=.5):
    ids=np.arange(p.size)
    for h in shifts:p=(1.-t)*p+t*p[ids^h]
    return p
def circuit(p,shifts,theta=None,mode='coherent'):
    """Exact address law by amplitudes, via all marker Walsh sign branches for small R."""
    D=p.size;ids=np.arange(D);z=fwht(np.sqrt(p))/np.sqrt(D)
    parity=np.array([i.bit_count()%2 for i in ids])
    if theta is None:theta=np.full(len(shifts),np.pi/2)
    branches=z[None,:]
    for h,t in zip(shifts,theta):
        marker=parity[ids&h];b=t*marker
        if mode=='dephased':
            c=np.cos(b/2);s=np.sin(b/2)
            branches=np.vstack([branches*v for v in (c*c,c*s,s*c,s*s)])
        else:branches=np.vstack([branches*np.cos(b),branches*np.sin(b)])
    return np.sum([abs(fwht(v))**2/D for v in branches],axis=0)
def inputs(g,X):
    s,b,*_=st.pilots(g,X);v=b/np.linalg.norm(b)
    return g.counts(X)/len(X),s*s,sc.tangent(g,s,v),st.norm2(.75*s+.25*b),s,v

# Fixed on the earlier observations by guard_dev.py
LEVEL=1.
GUARD=.625
def protect(emp,q,n):
    t=cutoff(emp.size,n)
    u=abs(fwht(emp));v=abs(fwht(q))
    return kernel(np.flatnonzero((u>LEVEL*t)|(v>GUARD*t)),emp.size.bit_length()-1)
def fitted(g,X):
    emp,pilot,q,*_=inputs(g,X)
    return q,protect(emp,q,len(X))
def fit(g,X):
    p,sh=fitted(g,X)
    return mix(p,sh)
def root_projection(p,sh):
    a=mix(np.sqrt(p),sh)
    return a*a/(a@a)
def orbit_ids(D,sh):
    # Canonical cosets in one pass per pivot. Dense orbit numbers and their inverse.
    ids=np.arange(D)
    for h in sh:ids=np.minimum(ids,ids[np.arange(D)^h])
    labels,inv=np.unique(ids,return_inverse=True)
    assert len(labels)==D>>len(sh)
    return inv

def fourier_guard(g,emp,n,delta=.05,preview=None):
    """Constraints that fix every complex exponential above the Fourier threshold.
    Output rows are binary masks orthogonal to the allowed XOR shifts."""
    B=g.B
    z=np.fft.fftn(emp.reshape((B,)*g.d)).ravel()
    threshold=np.sqrt(4*np.log(4*(g.M-1)/delta)/n)
    active=abs(z)>threshold
    if preview is not None:
        zp=np.fft.fftn(preview.reshape((B,)*g.d)).ravel()
        active|=abs(zp)>1./np.sqrt(n)
    strong=np.flatnonzero(active)
    checks=set();forbidden=0
    for k in strong:
        parity=0
        for j in range(g.d):
            f=(int(k)>>(j*g.bits))&(B-1)
            if f:
                first=g.bits-1-((f&-f).bit_length()-1)
                forbidden|=((1<<first)-1)<<(j*g.bits)
                parity|=1<<(j*g.bits+first)
        if parity:checks.add(parity)
    return sorted(checks)+[1<<j for j in range(g.m) if (forbidden>>j)&1],strong
def safe_shifts(g,emp,grad,n):
    u=np.abs(fwht(emp));v=np.abs(fwht(grad));t=cutoff(g.M,n)
    protected=np.flatnonzero((u>t)|(v>GUARD*t))
    more,_=fourier_guard(g,emp,n)
    return kernel(list(protected)+more,g.m)
def safe_fit(g,X):
    emp,pilot,grad,*_=inputs(g,X)
    return grad,safe_shifts(g,emp,grad,len(X))

def protected_shifts(g,emp,grad,n):
    u=np.abs(fwht(emp));v=np.abs(fwht(grad));t=cutoff(g.M,n)
    selected=np.flatnonzero((u>t)|(v>GUARD*t))
    extra,_=fourier_guard(g,emp,n,preview=grad)
    return kernel(list(selected)+extra,g.m)
def protected_fit(g,X):
    emp,pilot,grad,*_=inputs(g,X)
    return grad,protected_shifts(g,emp,grad,len(X))
