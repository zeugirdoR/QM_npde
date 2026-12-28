"""All-order fixed-family obstruction. Run in this directory with NumPy.
The circuit programs a map from d uniform bits to d parity outputs, using
exactly d round trips. No postselection and no mid-circuit measurements.
"""
from math import ceil,sqrt,log2
import numpy as np
from equality import SOURCE,DEST,IDENTITY

def visits(A,m=None):
    d=len(A);m=2*d if m is None else m
    assert A.shape==(d,d) and m>=2*d and np.all((A==0)|(A==1))
    w=m-1
    for t in range(2*d*w+1):
        # t=2*i*w is the shared left turnaround and starts row i.
        i,s=divmod(t,2*w)
        j=min(s,2*w-s)
        G=IDENTITY
        if i<d and s<=w:
            if j<d and A[i,j]:G=SOURCE
            if j==m-d+i:G=DEST
        yield j,G

def simulate(A,m=None):
    d=len(A);m=2*d if m is None else m
    M=1<<m
    a=np.zeros((M,2));a[:,0]=1/sqrt(M)
    tape=list(visits(A,m))
    expected=[*range(m)]+[i for k in range(d) for i in
                          (list(range(m-2,-1,-1))+(list(range(1,m)) if k<d-1 else []))]
    assert [j for j,G in tape]==expected
    assert len(tape)==2*d*(m-1)+1
    assert sum(G is SOURCE for j,G in tape)==int(A.sum())
    assert sum(G is DEST for j,G in tape)==d
    for j,G in tape:
        if G is IDENTITY:continue
        # Apply G by index pairing, independently of the analytical output law.
        block=1<<j
        v=a.reshape(-1,2,block,2)
        q=v.transpose(0,2,1,3).reshape(-1,4)@G.T
        a=q.reshape(-1,block,2,2).transpose(0,2,1,3).reshape(M,2)
        if G is DEST:assert np.max(abs(a[:,1]))<1.e-13
    return a

def integers(A):
    return [int(x) for x in A@(1<<np.arange(len(A),dtype=np.int64))]

def dimensions(rows,cols):
    # GF(2) Gaussian elimination on packed, masked rows.
    piv={}
    for v in rows:
        a=v&cols
        while a:
            k=a.bit_length()
            if k not in piv:
                piv[k]=a
                break
            a^=piv[k]
    return len(piv)

def cross(a,x,y):
    """Number of equal uniform bits that can be recovered on either side."""
    full=(1<<len(a))-1
    return (dimensions((z for i,z in enumerate(a) if y>>i&1),full^x)+
            dimensions((z for i,z in enumerate(a) if not(y>>i&1)),x))

def min_ranks(A):
    a=integers(A);d=len(a);lo=ceil(2*d/3);hi=2*d-lo
    minimum=d;tree=d;ns=nt=0
    for x in range(1<<d):
        for y in range(1<<d):
            size=x.bit_count()+y.bit_count()
            if not lo<=size<=hi:continue
            u=cross(a,x,y);tree=min(tree,u);nt+=1
            if size==d:minimum=min(minimum,u);ns+=1
    return minimum,tree,ns,nt

def check_grouping(A,x,y):
    # Independence check by enumerating actual signal outputs and recovering
    # the common output label without exchanging any information across a cut.
    d=len(A);a=integers(A);full=(1<<d)-1
    def prod(xx):
        return sum(((z&xx).bit_count()%2)<<i for i,z in enumerate(a))
    hist={}
    for z in range(1<<d):
        k=prod(z)
        # L knows z&x and k&y, R knows z&~x and k&~y.
        l=(prod(z&x)&(full^y), (k^prod(z&x))&y)
        r=((k^prod(z&(full^x)))&(full^y), prod(z&(full^x))&y)
        assert l==r
        hist[l]=hist.get(l,0)+1
    assert len(hist)==1<<cross(a,x,y) and len(set(hist.values()))==1

def check():
    rng=np.random.default_rng(127037)
    print('m d natural_r min_equal_size_r min_tree_balanced_r n_equal_size_cuts n_tree_balanced_cuts max_q_error')
    worst=0.;tot=0
    for d in (2,3,4,5,6,7,8,9):
        A=rng.integers(0,2,size=(d,d))
        a=integers(A);m=2*d
        psi=simulate(A)
        X=np.arange(1<<d)
        x=(X[:,None]>>np.arange(d))&1
        y=((x@A.T)%2)@(1<<np.arange(d))
        target=np.zeros(1<<m);target[X+(y<<d)]=2.**(-d)
        err=np.max(abs(target-(psi**2).sum(axis=1)))
        assert err<1.e-13 and np.max(abs(psi[:,1]))<1.e-13
        worst=max(worst,err)
        for _ in range(20):
            xx,yy=map(int,rng.integers(0,1<<d,2))
            check_grouping(A,xx,yy);tot+=1
        mid,tree,ns,nt=min_ranks(A)
        print(m,d,dimensions(a,(1<<d)-1),mid,tree,ns,nt,'%.3g'%err)
        if d in (8,9):print('  A rows (least-significant column first)',*[format(row,f'0{d}b')[::-1] for row in a])
    print('Worst output probability error',worst,'local equality histogram checks',tot)
    for d,m in ((2,6),(3,12),(4,12)):
        A=rng.integers(0,2,size=(d,d));psi=simulate(A,m)
        ids=np.arange(1<<m)
        xx=ids[:,None]>>np.arange(d)&1
        yy=(xx@A.T%2)@(1<<np.arange(d))
        target=((ids>>(m-d))==yy).astype(float)/2**(m-d)
        assert np.max(abs(target-(psi**2).sum(axis=1)))<1.e-13
    print('Additional unpaired signal bit tests passed')
    print('Analytical random matrix bounds only. d t log2_failure_upper r_MPS r_tree')
    for d,t in [(8,7),(12,9),(16,10),(32,13),(64,18),(128,24)]:
        print(d,t,'%.3f'%(2*d+4+log2(t+1)-t*t/2),max(0,d-t+1),max(0,ceil(2*d/3)-t+1))

if __name__=='__main__':check()
