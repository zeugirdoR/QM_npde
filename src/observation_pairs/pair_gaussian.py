"""Exact-in-arithmetic pair samplers. Bit 0 is least significant.
No enumeration of a register in the sampling routines. NumPy only.
"""
import math, sys, json, time
from pathlib import Path
import numpy as np

def bits_of(x,m):
    return np.fromiter(((int(x)>>j)&1 for j in range(m)),dtype=int,count=m)

def angles(x,xp,m,bits,a,u,ell):
    j=np.arange(m)
    return a*2.**(-u*(j%bits))*(1.+.35*np.sin(ell*(j+1)))*bits_of(x^xp,m)

def mask_angles(m, mask, edges):
    """One-site phase angles on walls for a full CZ chain and extra row Z signs."""
    z=bits_of(mask,m)
    steps=np.zeros(m+1,dtype=int)
    if edges and m>1:
        steps[0]=steps[-1]=1
        steps[1:-1]=-1
        z[1:-1]^=1
    steps[:m]+=2*(np.cumsum(z[::-1])[::-1]%2)
    return (steps%4)*(math.pi/2)

def rotate(G,index,angle):
    """Real orthogonal rotations in disjoint Majorana planes, both matrix axes."""
    j=index;k=j+1
    c=np.cos(angle)[:,None];s=np.sin(angle)[:,None]
    for g in (G,G.T):
        v,w=g[j],g[k]
        g[j]=c*v-s*w
        g[k]=s*v+c*w

def evolve(x,xp,m,bits=1,a=.55,u=1.,L=1,masks=None,boundary=None,edges=True):
    """Unmeasured real covariance. Only full-strength CZ chains or no edges."""
    if not (m>=1 and bits>0 and L>=1 and 0<=x<(1<<m) and 0<=xp<(1<<m)):
        raise ValueError('Invalid dimensions or row labels')
    masks=[0]*L if masks is None else masks
    boundary=[0]*(L-1) if boundary is None else boundary
    assert len(masks)==L and len(boundary)==L-1
    G=np.zeros((2*m+2,2*m+2))
    onsite=np.arange(0,2*m+2,2);links=onsite[:-1]+1
    G[onsite,onsite+1]=1-2*bits_of(x^(x<<1),m+1)
    G-=G.T.copy()
    for ell in range(L):
        t=2*angles(x,xp,m,bits,a,u,ell)
        rotate(G,links,t)
        rotate(G,onsite,mask_angles(m,masks[ell],edges))
        rotate(G,links,-t)
        if ell<L-1 and boundary[ell]:
            rotate(G,onsite,mask_angles(m,boundary[ell],False))
    return G

def condition(G,sign):
    """Condition on -i gamma_0 gamma_1 = sign and discard these two Majoranas."""
    p=(1.+sign*G[0,1])*.5
    if p<=0.:return 0.,None
    u=G[2:,0];v=G[2:,1];uv=np.outer(u,v)
    return min(1.,float(p)),G[2:,2:]-(sign/(2*p))*(uv-uv.T)

def draw(G,rng):
    """Sample m wall bits. The last wall is redundant by even parity."""
    y=0;b=0
    for j in range(G.shape[0]//2-1):
        sign=1 if rng.random()<(1.+G[0,1])*.5 else -1
        _,G=condition(G,sign)
        b^=int(sign<0);y|=b<<j
    return y

def probability(G,y):
    """Condition along a specified row. No exponentially long table."""
    wt=1.;walls=y^(y<<1)
    for j in range(G.shape[0]//2-1):
        p,G=condition(G,1-2*((walls>>j)&1))
        wt*=p
        if wt<1e-30:return wt
    return wt

def sample(x,xp,m,rng,**kwargs):
    return draw(evolve(x,xp,m,**kwargs),rng)

def transfer(x,xp,m,rng=None,y=None,bits=1,a=.55,u=1.,phi=math.pi,mask=0):
    """One sweep, including non-CZ controlled phases. Return a draw, or P(y|x,xp)."""
    if rng is None and y is None:raise ValueError('Supply an RNG or a target y')
    e=complex(math.cos(phi),math.sin(phi))
    def R(j):
        t=a*2.**(-u*(j%bits))*((x^xp)>>j&1)
        c=math.cos(t);s=math.sin(t)
        return ((c,-s),(s,c))
    v0=1.;v1=0.;w=1.;out=0
    for j in range(m):
        r=R(j);b=(x>>j)&1
        l0=(v0+v1)*r[0][b]
        l1=(v0+e*v1)*r[1][b]*(1-2*((mask>>j)&1))
        q=R(j+1)[1][(x>>(j+1))&1]**2 if j+1<m else 0.
        cand=[]
        for t in (0,1):
            f,g=l0*r[0][t],l1*r[1][t]
            p=(1-q)*abs(f+g)**2+q*abs(f+e*g)**2
            cand.append((p,f,g))
        den=cand[0][0]+cand[1][0]
        b=(y>>j)&1 if y is not None else int(rng.random()*den>=cand[0][0])
        p,v0,v1=cand[b]
        w*=p/den
        # A nearly impossible target may be dominated by absolute roundoff.
        if y is not None and w<1e-30:return w
        v0/=math.sqrt(p);v1/=math.sqrt(p);out|=b<<j
    return w if y is not None else out

def dense(x,xp,m,bits=1,a=.55,u=1.,L=1,masks=None,boundary=None,edges=True,phi=math.pi):
    """Independent small-system reference in the original row coordinates."""
    masks=[0]*L if masks is None else masks
    boundary=[0]*(L-1) if boundary is None else boundary
    v=np.eye(1,1<<m,x,dtype=complex).ravel()
    edge=np.array([int(z&(z>>1)).bit_count() for z in range(1<<m)])
    def phase(mask,angle):
        return np.exp(1j*angle*edge)*np.array([(-1)**((z&mask).bit_count()) for z in range(1<<m)])
    def apply(t):
        for j,h in enumerate(t):
            b=v.reshape(-1,2,1<<j)
            l=b[:,0].copy();r=b[:,1].copy()
            b[:,0]=math.cos(h)*l-math.sin(h)*r
            b[:,1]=math.sin(h)*l+math.cos(h)*r
    for ell in range(L):
        t=angles(x,xp,m,bits,a,u,ell)
        apply(t);v*=phase(masks[ell],phi if edges else 0);apply(-t)
        if ell<L-1:v*=phase(boundary[ell],0.)
    return abs(v)**2

def pfaffian_residual(phi,L=3,a=.55):
    """Actual output for (000,111), in the X-rotation gauge and wall basis."""
    v=np.eye(8)[0].astype(complex)
    w=np.array([z^(z<<1) for z in range(8)])
    o=np.array([(z&(z>>1)).bit_count() for z in range(8)])
    for ell in range(L):
        R=np.eye(1)
        for t in angles(0,7,3,1,a,1.,ell):
            c=np.cos(t);s=-1j*np.sin(t)
            R=np.kron([[c,s],[s,c]],R)
        v=R.conj().T@(np.exp(1j*phi*o)*(R@v))
    A=np.zeros(16,complex);A[w]=v
    return abs(A[0]*A[15]-A[3]*A[12]+A[5]*A[10]-A[9]*A[6])

def check():
    rng=np.random.default_rng(766210014)
    err={'covariance':0.,'transfer':0.,'one_and_two_bit':0.,'norm':0.,'pure':0.}
    nchecks=0
    for m in [1,2,3,4,5,6,7,8,9]:
        M=1<<m
        for idx in range(9):
            L=[1,1,2,3,4,m,2*m,2*m+1,3*m][idx]
            x=int(rng.integers(M));xp=(M-1)^x if idx%3!=0 else int(rng.integers(M))
            kw=dict(x=x,xp=xp,m=m,bits=1 if idx%2 else m,a=rng.uniform(-1.1,1.2),u=rng.uniform(0.,1.),L=L,
                    masks=rng.integers(M,size=L).tolist() if idx%2==0 else None,
                    boundary=rng.integers(M,size=L-1).tolist() if idx%2==0 else None,edges=idx!=6)
            G=evolve(**kw)
            ref=dense(**kw)
            q=np.array([probability(G,y) for y in range(M)])
            err['norm']=max(err['norm'],abs(q.sum()-1))
            err['pure']=max(err['pure'],np.max(abs(G@G+np.eye(G.shape[0]))))
            err['covariance']=max(err['covariance'],np.max(abs(q-ref)))
            for _ in range(3):
                assert (draw(G,rng)^x)&~(x^xp)==0
            nchecks+=1
            if L==1 and kw['edges']:
                for phi in (math.pi,math.pi/2,-.72):
                    ref=dense(phi=phi,**kw)
                    params={k:kw[k] for k in ['x','xp','m','bits','a','u']}
                    mask=kw['masks'][0] if kw['masks'] is not None else 0
                    probs=[transfer(y=y,phi=phi,mask=mask,**params) for y in range(M)]
                    err['transfer']=max(err['transfer'],np.max(abs(ref-probs)))
            if idx==1:
                z=1.-2*bits_of(x,m)
                t=2*angles(x,xp,m,kw['bits'],kw['a'],kw['u'],0)
                c=np.cos(t);s=np.sin(t)
                h=np.r_[1.,z*c,1.];g=z*s
                signs=np.array([1.-2*bits_of(b,m) for b in range(M)])
                means=z*(c*c+s*s*h[:-2]*h[2:])
                true=dense(**kw)
                err['one_and_two_bit']=max(err['one_and_two_bit'],np.max(abs(means-true@signs)))
                if m>=2:
                    pair=c[:-1]*c[1:]*h[1:-2]*h[2:-1]+c[:-1]*s[1:]*g[1:]*h[3:]+s[:-1]*c[1:]*g[:-1]*h[:-3]
                    err['one_and_two_bit']=max(err['one_and_two_bit'],np.max(abs(pair-true@(signs[:,:-1]*signs[:,1:]))))
    print('Dense vs covariance cases',nchecks,'max errors',err)
    assert max(err.values())<1.e-10
    witness=[pfaffian_residual(phi) for phi in (math.pi,math.pi/2)]
    print('Four-wall Pfaffian residuals, CZ and half phase',witness)
    assert witness[0]<1e-12 and abs(witness[1]-.2310881380782)<1e-12
    return err

def benchmark():
    """One complete coherent draw from a fresh fixed-complement input per timed call."""
    rng=np.random.default_rng(8911735);rows=[]
    for m in [12,24,48,96,192]:
        for L in [1,m]:
            timings=[]
            for i in range(8):
                x=int.from_bytes(rng.bytes((m+7)//8),'little')% (1<<m);xp=x^((1<<m)-1)
                t1=time.perf_counter_ns();G=evolve(x,xp,m,L=L);t2=time.perf_counter_ns()
                draw(G,rng);t3=time.perf_counter_ns()
                if L==1:transfer(x,xp,m,rng=rng)
                t4=time.perf_counter_ns()
                if i:timings.append([(t2-t1)*1.e-6,(t3-t2)*1.e-6,(t3-t1)*1.e-6,(t4-t3)*1.e-6 if L==1 else 0.])
            values=np.median(timings,0).tolist()
            row=dict(m=m,L=L,evolution_ms=values[0],readout_ms=values[1],total_ms=values[2],transfer_ms=values[3] if L==1 else None)
            print(row,flush=True);rows.append(row)
    return rows

if __name__=='__main__':
    check()
    if '--time' in sys.argv:
        out=benchmark()
        if '--save' in sys.argv:Path(__file__).with_name('pair_gaussian_time.json').write_text(json.dumps(out,indent=2))
