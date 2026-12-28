"""Repeated butterfly exchanges. Pure states, block-product approximations and Schmidt diagnostics."""
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','BLIS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[key]='1'
import sys,json,math
from functools import lru_cache
from pathlib import Path
from itertools import combinations
import numpy as np

# E[X^2/(1+X^2)] for X standard normal. This diagnostic uses Gaussian probes.
NU=1-math.sqrt(math.pi/2)*math.exp(.5)*math.erfc(1/math.sqrt(2))
GS=(.12,.35)
SIZES=(8,12,15,16,18)
WIDTHS=(1,2,4)
STEPS=(1,2,3,4)
def inputs(m,k):
    u=np.sin(np.arctan(np.random.default_rng(6107239+1000*m+k).normal(size=(m,3))))
    a,b,c=u.T
    z=(a*b+a*c+b*c)/3
    phase=2.25*(a*b*(c*c-NU)+a*c*(b*b-NU)+b*c*(a*a-NU))/3
    return z,phase

def local(z,phase):
    return np.stack([np.sqrt((1+z)/2),np.exp(1j*phase)*np.sqrt((1-z)/2)],1)

def unitary(g,d=.74):
    w=np.exp(-.5j*d);a=np.cos(g)*w.conjugate();b=-1j*np.sin(g)*w.conjugate()
    return np.array([[w,0.,0.,0.],[0.,a,b,0.],[0.,b,a,0.],[0.,0.,0.,w]])

@lru_cache(None)
def sweep(m):
    return [[(i,i+q) for i in range(m-q) if not i&q] for q in [1<<j for j in range((m-1).bit_length())]]

def kron_many(items):
    y=np.array([1.])
    for x in items:y=np.kron(y,x)
    return y

def layer_apply(v,G,edges):
    # Site 0 is the highest tensor axis. The choice of word order is immaterial here.
    m=v.shape[0].bit_length()-1
    x=v.reshape((2,)*(m*v.ndim))
    for i,j in edges:
        for s in range(v.ndim):
            a=(i+m*s,j+m*s)
            y=np.moveaxis(x,a,(0,1))
            x=np.moveaxis(((G if s==0 else G.conj())@y.reshape(4,-1)).reshape(y.shape),(0,1),a)
    return x.reshape(v.shape)
def advance(v,G,m):
    for edges in sweep(m):v=layer_apply(v,G,edges)
    return v

def initial_blocks(V,b):
    result=[]
    for start in range(0,len(V),b):
        v=kron_many(V[start:start+b]);result.append(np.outer(v,v.conj()))
    return result

@lru_cache(None)
def schedule(m,b):
    if b<1 or b&(b-1):raise ValueError('Block width must be a power of two')
    work=[]
    for edges in sweep(m):
        groups={}
        for i,j in edges:
            u,v=i//b,j//b
            groups.setdefault((u,v),[]).append((i%b,j%b+(b if v!=u else 0)))
        seen=set()
        for (u,v),gates in groups.items():
            assert not (seen&{u,v});seen.update([u,v])
            work.append((u,v,gates))
    return work

def block_step(B,G,b,m):
    """Store the density matrix of each block, contracting two blocks at a time."""
    A=B.copy()
    for i,j,edges in schedule(m,b):
        if i==j:A[i]=layer_apply(A[i],G,edges)
        else:
            a,c=len(A[i]),len(A[j])
            w=layer_apply(np.kron(A[i],A[j]),G,edges).reshape(a,c,a,c)
            A[i]=np.einsum('ikjk->ij',w);A[j]=np.einsum('kikj->ij',w)
    # Renormalizing removes accumulated trace roundoff.
    return [x/x.trace().real for x in A]

def distribution(B):
    return kron_many([np.maximum(0,x.diagonal().real) for x in B])
def signs(p):
    m=len(p).bit_length()-1
    return np.array([a[0]-a[1] for a in (p.reshape(-1,2,1<<(m-i-1)).sum(axis=(0,2)) for i in range(m))])

def independent_step(z,w,g,d=.74):
    z=z.copy();w=w.copy()
    c,s=np.cos(g),np.sin(g);a,b=np.cos(d),np.sin(d)
    for edges in sweep(len(z)):
        for i,j in edges:
            h=z[i];k=z[j];u=w[i];v=w[j]
            dZ=s*s*(k-h)+s*c*(u*v.conjugate()).imag
            z[i]+=dZ;z[j]-=dZ
            w[i]=c*u*(a+1j*b*k)+s*v*(b-1j*a*h)
            w[j]=c*v*(a+1j*b*h)+s*u*(b-1j*a*k)
    return z,w

def rms(v):return float(np.mean(abs(v)**2)**.5)

@lru_cache(None)
def balanced(m):
    """Choose the balanced cut with fewest interacting edges, breaking ties by bit mask."""
    masks=np.fromiter((sum(1<<i for i in a) for a in combinations(range(m),m//2)),np.int64)
    crossing=np.zeros(len(masks),np.int32)
    for edges in sweep(m):
        for i,j in edges:crossing+=((masks>>i)^(masks>>j))&1
    val=int(crossing.min());mask=int(masks[crossing==val].min())
    return [i for i in range(m) if mask>>i&1],val

def compression(v,m):
    sel,cross=balanced(m)
    x=np.moveaxis(v.reshape((2,)*m),sel,range(len(sel))).reshape(1<<len(sel),-1)
    p=np.linalg.svd(x,compute_uv=False)**2;p/=p.sum()
    return dict(rank999=int(np.searchsorted(p.cumsum(),.999))+1,tail16=float(p[16:].sum()),
                entropy=float(-p@np.log2(np.maximum(p,1e-300))))

@lru_cache(None)
def counts(m):return np.fromiter((i.bit_count() for i in range(1<<m)),np.int16)
def sectors(p,m):return np.bincount(counts(m),weights=p)
def probe(m,k,g,verify=False):
    G=unitary(g);z,phi=inputs(m,k);V=local(z,phi)
    y=kron_many(V);no=kron_many(local(z,0.))
    p0=abs(y)**2;h0=sectors(p0,m)
    widths=WIDTHS if not verify else (*WIDTHS,8)
    blocks={b:initial_blocks(V,b) for b in widths}
    iz,iw=z,np.sqrt(1-z*z)*np.exp(1j*phi)
    runs=[]
    for t in STEPS:
        y=advance(y,G,m);no=advance(no,G,m)
        p=abs(y)**2;exact=signs(p);se=sectors(p,m)
        iz,iw=independent_step(iz,iw,g)
        row=dict(m=m,seed=k,g=g,sweeps=t,phase_rms=rms(exact-signs(abs(no)**2)),change=rms(exact-z),
                 count_max=float(abs(se-h0).max()),shot64=float(np.sqrt(np.mean(1-exact**2)/64)))
        assert row['count_max']<1.e-10
        for b in widths:
            blocks[b]=block_step(blocks[b],G,b,m)
            # Full expansion of the approximate word distribution for validation only.
            q=distribution(blocks[b]);d=signs(q);assert abs(q.sum()-1)<1.e-11
            row['b'+str(b)]=dict(rms=rms(d-exact),word_tv=float(abs(p-q).sum()/2),
                sector_tv=float(abs(se-sectors(q,m)).sum()/2),drift=float(abs(d.mean()-z.mean())))
            assert abs(d.mean()-z.mean())<1.e-10
            if b==1:assert abs(iz-d).max()<1.e-10
            if t==1:assert abs(d-exact).max()<1.e-10
            if b>=m:assert row['b'+str(b)]['word_tv']<1.e-10
        if not verify:row.update(compression(y,m))
        runs.append(row)
    return runs

def diagonal_check():
    m=8;R=2;d=.74;G=unitary(0.,d)
    y=kron_many(local(np.zeros(m),np.zeros(m)))
    for _ in range(R):y=advance(y,G,m)
    p=np.linalg.svd(y.reshape(16,16),compute_uv=False)**2
    pred=kron_many([np.array([np.cos(R*d/2)**2,np.sin(R*d/2)**2]) for _ in range(m//2)])
    err=float(abs(p-np.sort(pred)[::-1]).max())
    tv=float(abs(abs(y)**2-1/len(y)).sum()/2)
    assert max(err,tv)<1.e-12
    return dict(spectrum_max=err,uniform_tv=tv)

def checks():
    x=[d for m in [3,4,5,7,8] for g in GS for d in probe(m,903,g,True)]
    assert max(r['b1']['rms'] for r in x if r['sweeps']==2)>.01
    return dict(diagonal=diagonal_check(),case_sweeps=len(x),full_block_tv_max=max(r['b8']['word_tv'] for r in x),
                single_mean_rms_max=max(r['b1']['rms'] for r in x if r['sweeps']==1),
                charge_sector_max=max(r['count_max'] for r in x))

def med(r,k):return round(float(np.median([a[k] for a in r])),7)
def display(out):
    print('Validation',out['checks'])
    if 'rows' not in out:return
    print('Cuts',out['cuts'])
    print('Max charge sector error',max(x['count_max'] for x in out['rows']))
    print('Max one-sweep RMS',max(x['b1']['rms'] for x in out['rows'] if x['sweeps']==1))
    print('g m passes r999 tail16 entropy phase_rms shot64 b1_rms b2_rms b4_rms b4_word_tv b4_count_tv')
    for g in GS:
        for m in SIZES:
            for t in STEPS:
                r=[x for x in out['rows'] if x['g']==g and x['m']==m and x['sweeps']==t]
                b=[x['b4'] for x in r]
                print(g,m,t,*[med(r,k) for k in ['rank999','tail16','entropy','phase_rms','shot64']],
                      *[med([x['b'+str(w)] for x in r],'rms') for w in WIDTHS],med(b,'word_tv'),med(b,'sector_tv'))
if __name__=='__main__':
    f=Path(__file__).with_suffix('.json')
    if '--read' in sys.argv:out=json.loads(f.read_text())
    else:
        out=dict(checks=checks())
        if '--check' not in sys.argv:
            out['cuts']={str(m):balanced(m) for m in SIZES}
            out['rows']=[x for m in SIZES for k in range(3) for g in GS for x in probe(m,k,g)]
            if '--save' in sys.argv:f.write_text(json.dumps(out,indent=1)+'\n')
            else:
                old=json.loads(f.read_text())
                for r,q in zip(out['rows'],old['rows'],strict=True):
                    assert r['rank999']==q['rank999'] and abs(r['tail16']-q['tail16'])<1.e-9
                    assert abs(r['phase_rms']-q['phase_rms'])<1.e-9
                    for b in ['b1','b2','b4']:
                        assert all(abs(v-q[b][k])<1.e-9 for k,v in r[b].items())
    display(out)
