"""Reference checks for a bounded-action memory, using only NumPy and the standard library."""
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[k]='1'
from pathlib import Path
from math import pi,cos,sin,log,ceil,lgamma
import sys,json,numpy as np

def rotate(y,g):
    """Apply E in the one-excitation subspace."""
    z=np.array(y,dtype=float)
    c=cos(g);s=sin(g)
    for off in (0,1):
        for j in range(off,len(z)-1,2):z[j],z[j+1]=c*z[j]+s*z[j+1],-s*z[j]+c*z[j+1]
    return z

def write(v,x):
    for j,t in enumerate(x):
        if t==0:continue
        p=v.reshape(-1,2,1<<j)
        c=cos(t/2);s=sin(t/2)
        a=p[:,0,:].copy();b=p[:,1,:]
        p[:,0,:]=c*a-s*b;p[:,1,:]=s*a+c*b

def couple(v,w,g,adj=False):
    if adj:g=-g
    c=cos(g);s=sin(g);ph=complex(c,s)
    for off in ((1,0) if adj else (0,1)):
        for i in range(off,w-1,2):
            p=v.reshape(-1,4,1<<i)
            a=p[:,2].copy();b=p[:,1]
            p[:,2]=c*a-s*b;p[:,1]=s*a+c*b;p[:,3]*=ph

def pulse(v,y,g):
    couple(v,len(y),g);write(v,y);couple(v,len(y),g,True)

def evolve(x,y,g,L,s=1):
    v=np.zeros(1<<len(x),complex);v[0]=1.
    for _ in range(L):write(v,np.array(x)/L);pulse(v,np.array(y)*(s/L),g)
    return v

def probability(v,j):return float(np.linalg.norm(v.reshape(-1,2,1<<j)[:,1,:])**2)
def local(x,y,g,L,s,j,r=None):
    """The y vector includes any compensation, applied before cone restriction."""
    if r is None:r=L
    low=max(2*(j//2-r),0);high=min(2*(j//2+r+1),len(x))
    if high-low>22:raise MemoryError('Dense cone exceeded the reference cap')
    z=np.array(y[low:high],dtype=float)
    if low:z[0]=0.
    if high<len(x):z[-1]=0.
    return probability(evolve(x[low:high],z,g,L,s),j-low)

def approximate(x,y,g,L,s,r):
    """Interaction-picture approximation, expanded on the full register for verification.
    Cut before cell indices 2r,4r,..., with minimum block size 2r except at the end.
    Each correction below touches at most 2r cells.
    """
    n=len(x);a=np.asarray(x)/L;b=s*np.asarray(y)/L
    cuts=list(range(4*r,n,4*r));v=np.zeros(1<<n,complex);v[0]=1.
    b0=b.copy()
    for c in cuts:b0[c-1:c+1]=0.
    for c in cuts:
        i=max(0,c-2*r);j=min(n,c+2*r)
        ax=np.zeros(n);ax[i:j]=a[i:j]
        by=np.zeros(n);by[i:j]=b0[i:j]
        if i:by[i]=0.
        if j<n:by[j-1]=0.
        actual=by.copy();actual[c-1:c+1]=b[c-1:c+1]
        # Product of the restricted interaction-picture corrections telescopes.
        for _ in range(L):write(v,ax);pulse(v,actual,g)
        for _ in range(L):pulse(v,-by,g);write(v,-ax)
    for _ in range(L):write(v,a);pulse(v,b0,g)
    return v

def block_draw(x,y,g,L,s,r,rng,forced=None):
    """Draw every memory bit with the two-layer block algorithm.
    Supplying a fixed output word instead returns its probability for verification.
    r is a radius in two-qubit cells. r>=L gives exact draws in ideal arithmetic.
    """
    if r<1 or L<1 or len(x)!=len(y) or not len(x):raise ValueError('Invalid block or register')
    n=len(x);m=4*r
    if min(n,6*r)>22:raise MemoryError('Reference cap is 22 live qubits')
    a=np.asarray(x)/L;b=s*np.asarray(y)/L
    def segment(i,j):
        ax=a[i:j];by=b[i:j].copy()
        if i:by[0]=0.
        if j<n:by[-1]=0.
        return ax,by
    output=0;mass=1.;incoming=None
    for start in range(0,n,m):
        stop=min(start+m,n);N=stop-start
        A,B=segment(start,stop)
        if stop<n:
            i=stop-2*r;j=min(n,stop+2*r)
            ax,by=segment(i,j)
            w=np.zeros(1<<(j-i),complex);w[0]=1.
            for _ in range(L):write(w,ax);pulse(w,by,g)
            by[2*r-1:2*r+1]=0.
            for _ in range(L):pulse(w,-by,g);write(w,-ax)
            if incoming is None:
                incoming=np.zeros(1<<(2*r),complex);incoming[0]=1.
            state=np.kron(w,incoming)
        else:
            state=np.zeros(1<<N,complex)
            if incoming is None:state[0]=1.
            else:state[:len(incoming)]=incoming
        # The high bits label the left half of the next block. They are spectators.
        for _ in range(L):write(state,A);pulse(state,B,g)
        state=state.reshape(-1,1<<N)
        p=(np.abs(state)**2).sum(0)
        assert abs(p.sum()-1)<1.e-9
        if forced is None:
            u=rng.random()*p.sum()
            z=int(np.searchsorted(np.cumsum(p),u,side='right'))
        else:z=(forced>>start)&((1<<N)-1)
        if p[z]==0:
            if forced is None:raise ArithmeticError('Zero-probability output')
            return 0.
        output|=z<<start;mass*=p[z]
        incoming=state[:,z]/np.sqrt(p[z])
    return output if forced is None else mass

def drawcheck():
    rng=np.random.default_rng(204897);err=0.;count=0
    for w,r,L in [(9,1,1),(9,1,3),(12,2,2),(13,2,4),(14,3,4)]:
        x,y=rng.uniform(-1.5,1.5,size=(2,w));g=pi/4;y=rotate(y,g)
        p=abs(approximate(x,y,g,L,-1,r))**2
        for j in range(15):
            v=block_draw(x,y,g,L,-1,r,rng)
            q=block_draw(x,y,g,L,-1,r,rng,forced=v)
            err=max(err,float(abs(p[v]-q)));count+=1
    assert err<1.e-10
    samples=[]
    for n,L in ((4096,1),(1024,2),(128,3)):
        x,y=rng.uniform(-1.5,1.5,size=(2,n));g=pi/4
        z=block_draw(x,rotate(y,g),g,L,1,L,rng)
        samples.append(dict(width=n,rounds=L,max_live=6*L,ones=z.bit_count()))
    return dict(probability_checks=count,max_error=err,draws=samples)

def stats(v):
    s=np.linalg.svd(v.reshape(1<<((v.size.bit_length()-1)//2),-1),compute_uv=False)
    p=s*s
    assert abs(p.sum()-1)<1.e-10
    return dict(r999=int(np.searchsorted(np.cumsum(p),.999)+1),
                entropy=float(-(p@np.log2(np.maximum(1.e-300,p)))),capacity=len(p),
                tail4=float(np.sum(p[4:])),tail16=float(np.sum(p[16:])))

def bound(J,b,r,L):
    if L<=r:return 0.
    return b*np.exp((r+1)*log(2*J)-lgamma(r+2))
def checks():
    from twin_gate.verify import logical
    rng=np.random.default_rng(1394501);joints=cones=0;err=cone=0.
    for w in (1,2,3,4,7,8,10):
        for L in (1,2,3,5):
            for s in (-1,1):
                x,y=rng.uniform(-pi/2,pi/2,size=(2,w))
                g=(pi/4 if s==1 else -pi/8)
                if s==1:y=rotate(y,g)
                v=evolve(x,y,g,L,s)
                v0=np.array(logical(x,y,g,L,s))
                err=max(err,float(np.max(abs(v0-v))))
                joints+=len(v)
                for j in range(w):
                    p=local(x,y,g,L,s,j)
                    cone=max(cone,abs(p-probability(v0,j)));cones+=1
    assert err<1.e-11 and cone<1.e-11
    return dict(amplitudes=joints,amp_error=err,bit_laws=cones,cone_error=cone)
def block_test():
    rng=np.random.default_rng(15871113);vals=[]
    for w in (11,14):
        for L in (2,6):
            for g in (pi/8,pi/4):
                x,y=rng.uniform(-1.45,1.45,size=(2,w));y=rotate(y,g)
                ideal=evolve(x,y,g,L)
                for r in (1,2,3):
                    z=approximate(x,y,g,L,1,r)
                    m=len(list(range(4*r,w,4*r)))
                    err=float(np.linalg.norm(z-ideal))
                    tv=float(abs(abs(z)**2-abs(ideal)**2).sum()/2)
                    J=max((abs(y[j])+abs(y[j+1]))/2 for j in range(1,w-1,2))
                    lim=float(bound(J,m,r,L))
                    assert tv<err+1.e-10 and err<lim+1.e-10
                    vals.append(dict(w=w,g=g,L=L,r=r,cuts=m,norm_error=err,tv=tv,bound=lim))
    return vals
def ranks():
    rng=np.random.default_rng(542156)
    out=[]
    for w in (8,12,16):
        x,y=rng.uniform(-pi/2,pi/2,size=(2,w))
        for g in ((pi/8,pi/4) if w<16 else (pi/4,)):
            for rotated in (False,True):
                z=rotate(y,g) if rotated else y
                for L in (1,2,4,8,16):
                    for stress in (False,True):
                        t=L if stress else 1
                        v=evolve(t*x,t*z,g,L)
                        out.append(dict(w=w,L=L,g=g,stress=stress,rotated=rotated,**stats(v)))
    return out
def study():
    report=dict(checks=checks(),draws=drawcheck(),blocks=block_test(),ranks=ranks())
    rng=np.random.default_rng(511737);w=65536
    x,y=rng.uniform(-pi/2,pi/2,size=(2,w));j=31001
    z=rotate(y,pi/4)
    report['large']=[dict(w=w,L=L,j=j,sign=s,p=local(x,z,pi/4,L,s,j)) for L in (1,2,3,4) for s in (-1,1)]
    return report
def show(db):
    print(db['checks']);print(db['draws'])
    for key in ['blocks','ranks','large']:
        for row in db[key]:print(row)
if __name__=='__main__':
    import contextlib
    f=Path(__file__).with_suffix('.json')
    if '--read' in sys.argv:show(json.loads(f.read_text()))
    elif '--check' in sys.argv:print(checks())
    else:
        db=study();show(db)
        if '--save' in sys.argv:
            f.write_text(json.dumps(db,indent=1)+'\n')
            with f.with_suffix('.txt').open('w') as logf,contextlib.redirect_stdout(logf):show(db)
        else:
            old=json.loads(f.read_text())
            for a,b in zip(db['ranks'],old['ranks'],strict=True):assert a['r999']==b['r999'] and abs(a['entropy']-b['entropy'])<1.e-8
            for a,b in zip(db['large'],old['large'],strict=True):assert abs(a['p']-b['p'])<1.e-9
