"""Conditional observable certificates for alternating exchange Droplets.
Run beside alt_gate/verify.py. Uses only NumPy and the standard library.
"""
from fractions import Fraction as F
from math import atan, pi, comb
from pathlib import Path
import argparse
import json
import os
for name in ("MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","BLIS_NUM_THREADS"):
    os.environ[name]="1"
import numpy as np


def indices(n,i,j):
    s=np.arange(1<<n)
    lo=s[(((s>>i)&1)==0)&(((s>>j)&1)==1)]
    return lo,lo^(1<<i)^(1<<j)


def rotate(A,n,i,j,cs,p=None):
    x,y=indices(n,i,j)
    c,s=cs
    u,v=A[x],A[y]
    if p is None:
        A[x],A[y]=c*u-s*v,s*u+c*v
    else:
        A[x],A[y]=(c*u-s*v)%p,(s*u+c*v)%p


def vertical(A,n,shift,g,cs,p=None):
    for j in [*range(g-1),*reversed(range(g-1))]:
        rotate(A,n,j+shift,j+1+shift,cs,p)


def cs(t):
    return np.cos(t),np.sin(t)


def overlap(g):
    return np.array([(i&(i>>g)&((1<<g)-1)).bit_count() for i in range(1<<(2*g))])


def spins(g):
    return np.array([1-2*((np.arange(1<<g)>>r)&1) for r in range(g)])


def layout(m,b,a,u):
    d=m//b
    assert d*b==m
    return [((k%d)*b+k//d,a*2**(-u*(k//d))) for k in range(m)]


def pooled_means(rows,m,b,a,u,c):
    """Return unconditional means for one uniformly chosen output row, in label order."""
    order=layout(m,b,a,u)
    h=None
    result=np.zeros(m)
    for k,(j,t) in enumerate(order):
        z=sum((x>>j)&1 for x in rows)/len(rows)
        if k==0:
            h=z
        else:
            l,t0=order[k-1]
            s=np.sin(c*t0)**2
            result[l],h=(1-s)*h+s*z,s*h+(1-s)*z
    result[order[-1][0]]=h
    return result


def row_law(rows,m,b,a,u,c,phi,mode='coherent'):
    """Column transfer with diagonal events. Enumerate all labels for small checks."""
    assert mode in ('coherent','cut','mid')
    g=len(rows)
    D=1<<g
    order=layout(m,b,a,u)
    V=[]
    fresh=[]
    def diagonal(R):
        return np.diag(np.diag(R))
    for j,t in order:
        A=np.eye(D)
        vertical(A,g,0,g,cs(t/2))
        x=sum(((v>>j)&1)<<r for r,v in enumerate(rows))
        R=np.outer(A[:,x],A[:,x])
        fresh.append(diagonal(R) if mode=='mid' else R)
        V.append(A)
    ans=np.zeros(1<<m)
    for r in range(g):
        labels=(np.arange(D)>>r)&1
        messages={0:fresh[0]}
        for k,(j,t) in enumerate(order[:-1]):
            theta=c*t
            U=np.diag(np.exp(1j*phi*overlap(g)))
            for i in range(g):
                rotate(U,2*g,i+g,i,cs(theta))
            vertical(U,2*g,g,g,cs(-t/2))
            vertical(U,2*g,0,g,cs(theta/2))
            out={}
            for label,R in messages.items():
                B=(U@np.kron(R,fresh[k+1])@U.T.conj()).reshape(D,D,D,D)
                for bit in [0,1]:
                    X=np.einsum('ikil,i->kl',B,labels==bit)
                    if mode=='cut' and k<m-2:
                        X=diagonal(X)
                    out[label|(bit<<j)]=X
            messages=out
        for label,R in messages.items():
            probs=np.diag(V[-1].T@R@V[-1]).real
            for bit in [0,1]:
                ans[label|(bit<<order[-1][0])]+=probs[labels==bit].sum()/g
    return ans


def compare():
    from alt_gate.verify import logical,dephased
    params=[
        ([0,3,6],3,1,.65,0.,.5,pi),
        ([1,4,9],4,2,.77,.75,.83,pi/2),
        ([14,1],4,1,.65,0.,0.,pi/2),
        ([6,5,1,3],3,1,.65,0.,.5,pi/2),
        ([4,11],4,2,1.07,.3,-.62,.881),
    ]
    report={}
    for mode in ['coherent','mid','cut','deph']:
        delta=[]
        means=[]
        for rows,m,b,a,u,c,phi in params:
            ref=logical(rows,b,m,a,u,c,phi)[0] if mode=='coherent' else dephased(rows,b,m,a,u,c,phi,mode)
            if mode!='deph':
                q=row_law(rows,m,b,a,u,c,phi,mode)
                delta.append(float(np.max(np.abs(q-ref))))
            exact=pooled_means(rows,m,b,a,u,c)
            means.append(float(np.max(abs((1-spins(m))@ref/2-exact))))
        assert max(means+delta)<2e-12
        report[mode]={'groups':len(params),'max_pooled_bit_error':max(means),
                      'max_pooled_label_error':max(delta,default=None)}
    return report


def fraction_witness(half,mask):
    """g=2. Integer pairs encode complex rationals. All denominators explicit."""
    assert mask in (1,2)
    c,s,t=(7,24,25) if half else (4,3,5)
    # For g=2 each palindromic column sweep is a single full rotation.
    def whole(A,n,i,j):
        x,y=indices(n,i,j)
        u,v=A[x],A[y]
        A*=t
        A[x],A[y]=c*u-s*v,s*u+c*v
    W=np.eye(4,dtype=object)
    whole(W,2,0,1)
    U=np.eye(16,dtype=object)
    for i in range(2):
        whole(U,4,i+2,i)
    U=np.kron(W.T,W)@U
    powers=overlap(2)*(1 if half else 2)
    real=U*np.array([1,0,-1,0],dtype=object)[powers%4]
    imag=U*np.array([0,1,0,-1],dtype=object)[powers%4]
    Z=spins(2).astype(object)
    def fresh(q):
        signs=np.array([(-1)**(int(y)&q).bit_count() for y in range(4)],dtype=object)
        return (W*signs)@W.T
    def advance(X,q,z=None):
        Xr,Xi,den=X
        A=fresh(q)
        B,C=np.kron(Xr,A),np.kron(Xi,A)
        E=real@B-imag@C
        H=real@C+imag@B
        def trace(Y):
            Y=Y.reshape(4,4,4,4)
            return sum(Y[i,:,i,:]*(1 if z is None else z[i]) for i in range(4))
        return trace(E@real.T+H@imag.T),trace(H@real.T-E@imag.T),den*4*t**10
    def finish(X):
        val=0
        for z in Z:
            B,C,den=advance(X,mask,z)
            assert (np.diag(W.T@C@W)@z)==0
            val+=F(int(np.diag(W.T@B@W)@z),2*den*t*t)
        return val
    def ratio(X,Y):
        a,b,d=X
        v,w,e=Y
        idx=tuple(np.argwhere(a!=0)[0])
        r=F(int(v[idx])*d,int(a[idx])*e)
        assert r!=0 and np.all(v*(d*r.denominator)==a*(e*r.numerator))
        assert np.all(w*(d*r.denominator)==b*(e*r.numerator))
        return r
    X0=(fresh(mask),np.zeros((4,4),dtype=object),4*t*t)
    push=lambda X: advance(X,3 if half else mask)
    X1=push(X0)
    X2=push(X1)
    if half:
        step=ratio(X1,X2)
        start=finish(X1)
        chosen=start*step**5
    else:
        step=ratio(X1,push(X2))
        start=finish(X2)
        chosen=start*step**4
    assert start and abs(step)<1
    return dict(start=str(start),ratio=str(step),start_decimal=float(start),ratio_decimal=float(step),
                example_m=8 if half else 12,example_degree=14 if half else 12,
                example_value=float(chosen),example_rational=str(chosen))


def rank_mod(A,p):
    """Modular elimination on rows, all intermediates safe in int64 for p=65537."""
    A=A.copy()%p
    row=0
    for j in range(A.shape[1]):
        hits=np.flatnonzero(A[row:,j])
        if len(hits)==0:
            continue
        i=row+hits[0]
        A[[row,i]]=A[[i,row]]
        A[row,j:]=A[row,j:]*pow(int(A[row,j]),-1,p)%p
        A[row+1:,j:]=(A[row+1:,j:]-A[row+1:,j:j+1]*A[row,j:])%p
        row+=1
    return row


def rank_witness(g,half,modular=True,old=False,check=False):
    """m=4. Split the input after two columns and measure pooled last-pair parity."""
    p=65537 if modular else None
    D=1<<g
    # For the exact check beta/2=2 atan(1/12), a=2 beta, c=1/2.
    if modular:
        C,S=(143*pow(145,-1,p))%p,(24*pow(145,-1,p))%p
        beta_half=(C,S)
        alpha_half=((C*C-S*S)%p,2*C*S%p)
        dtype=np.int64
    else:
        beta_half,alpha_half=cs(.65/4),cs(.65/2)
        dtype=np.complex128
    beta=alpha_half
    if old:
        beta=beta_half=(1,0)
    U=np.eye(D,dtype=dtype)
    vertical(U,g,0,g,alpha_half,p)
    def red(x):
        return x%p if modular else x
    def kernel(sign):
        K=np.kron(np.eye(D,dtype=dtype),U)
        phase=overlap(g)*(1 if half else 2)
        if modular:
            # i maps to 256. Apply conjugation BEFORE reduction.
            factor=np.array([1,sign*256,-1,-sign*256],dtype=dtype)[phase%4]
        else:
            factor=np.array([1,sign*1j,-1,-sign*1j])[phase%4]
        K=red(K*factor[:,None])
        for j in range(g):
            rotate(K,2*g,j+g,j,beta,p)
        vertical(K,2*g,g,g,(alpha_half[0],-alpha_half[1]),p)
        vertical(K,2*g,0,g,beta_half,p)
        # Entries indexed by outgoing left/right and incoming memory/fresh label.
        return K.reshape(D,D,D,D)
    K=kernel(1)
    C=kernel(-1) if half else K
    pop=np.array([x.bit_count() for x in range(D)])
    sectors=[np.flatnonzero(pop==z) for z in range(g+1)]
    ix=np.concatenate([np.repeat(s,len(s)) for s in sectors])
    iy=np.concatenate([np.tile(s,len(s)) for s in sectors])
    Q=len(ix)
    assert Q==comb(2*g,g)
    def first(K):
        return red(K.transpose(0,1,3,2)@U).transpose(3,2,1,0)
    L=red(first(K)@first(C).swapaxes(-1,-2)).reshape(D*D,D,D)
    L=L[:,ix,iy]
    def terminal(K):
        return red(U.T@K.reshape(D,D,D*D)).reshape(D,D,D,D).transpose(3,2,0,1).reshape(D,D,D*D)
    weights=(spins(g).T@spins(g)).ravel()
    B=red((terminal(C)*weights)@terminal(K).swapaxes(-1,-2))
    B=B[:,ix,iy]
    R=np.zeros((D,D,Q),dtype=dtype)
    K=K.transpose(3,2,1,0).copy()
    C=C.transpose(3,2,1,0).copy()
    # Pull B back through the penultimate channel. Fill blocks only for
    # equal-charge incoming bra/ket and equal-charge outgoing bra/ket.
    for x in range(D):
        M=np.zeros((Q,Q),dtype=dtype)
        i=0
        for n,a in enumerate(sectors):
            j=0
            for t,r in enumerate(sectors):
                value=n+int(pop[x])-t
                if 0<=value<=g:
                    l=sectors[value]
                    ind=np.ix_(a,r,l)
                    base=C[x][ind].reshape(-1,len(l))@K[x][ind].reshape(-1,len(l)).T
                    block=base.reshape(len(a),len(r),len(a),len(r)).transpose(0,2,1,3)
                    M[i:i+len(a)**2,j:j+len(r)**2]=red(block.reshape(len(a)**2,-1))
                j+=len(r)**2
            i+=len(a)**2
        R[x]=red(B@M.T)
    R=R.reshape(D*D,Q)
    upper=Q if half else (Q+D)//2
    if modular:
        # The entrywise Frobenius pairing on all blocks (half) or
        # symmetric blocks (pi) is nondegenerate (pair X_ij with Y_ji), since p is odd.
        lr,rr=rank_mod(L,p),rank_mod(R,p)
        assert lr==rr==upper
        return dict(g=g,phase='pi/2' if half else 'pi',prefix=lr,suffix=rr,rank=upper)
    F=L@R.conj().T/g
    assert np.max(np.abs(F.imag))<2e-13
    F=F.real
    if check:
        from alt_gate.verify import logical
        rng=np.random.default_rng(5029)
        for a,x,y,z in rng.integers(D,size=(10,4)):
            rows=[sum(((int(v)>>r)&1)<<k for k,v in enumerate((a,x,y,z))) for r in range(g)]
            ref=logical(rows,1,4,.65,0.,0. if old else .5,pi/2 if half else pi)[0]
            assert abs(F[a*D+x,y*D+z]-np.dot(spins(4)[2]*spins(4)[3],ref))<1e-12
    s=np.linalg.svd(F,compute_uv=False)
    rank=int(np.sum(s>1e-10*s[0]))
    if not old:
        assert rank==upper
    return dict(g=g,phase='pi/2' if half else 'pi',c=0 if old else .5,
                rank=rank,largest=float(s[0]),last_retained=float(s[rank-1]),
                first_excluded=float(s[rank]),rank_at_1pct_relative_frobenius=int(np.count_nonzero(
                    np.cumsum(s[::-1]**2)>.01**2*np.sum(s**2))))


def walsh_check(half):
    """Exhaustive independent check of the m=4 coefficient on 256 data sets."""
    from alt_gate.verify import logical
    val=0.
    a=atan(.75)*(2 if half else 1)
    for i in range(16):
        for j in range(16):
            ref=logical([i,j],1,4,a,0.,1.,pi/2 if half else pi)[0]
            sign=(-1)**(i.bit_count()+((j&6).bit_count() if half else 0))
            val+=sign*np.dot(spins(4)[2]*spins(4)[3],ref)/256
    result=fraction_witness(half,1)
    assert result==fraction_witness(half,2)
    expected=result['start_decimal']*(result['ratio_decimal'] if half else 1)
    result['m4_enumerated_value']=float(val)
    result['m4_absolute_error']=float(abs(expected-val))
    assert result['m4_absolute_error']<1e-12
    return result


def run():
    return dict(independent_checks=compare(),
                rational_walsh={'pi':walsh_check(False),'pi/2':walsh_check(True)},
                exact_rank=dict(prime=65537,a=8*atan(1/12),c=.5,
                                certificates=[rank_witness(g,h) for g in range(2,6) for h in (True,False)]),
                numerical_rank=dict(a=.65,relative_threshold=1e-10,
                                    tests=[rank_witness(g,h,False,old,g<=3)
                                           for g in range(2,6) for h in (True,False) for old in (False,True)]))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    options=parser.add_mutually_exclusive_group()
    options.add_argument('--save',action='store_true',help='Recompute and write alt_transfer.json')
    options.add_argument('--read',action='store_true',help='Show the archived results without rerunning')
    args=parser.parse_args()
    path=Path(__file__).with_suffix('.json')
    result=json.loads(path.read_text()) if args.read else run()
    if args.save:
        path.write_text(json.dumps(result,indent=2)+'\n')
    for key,item in result['independent_checks'].items():
        print(key,item)
    for key,item in result['rational_walsh'].items():
        print(key,'base',item['start_decimal'],'ratio',item['ratio_decimal'],
              'm',item['example_m'],'coefficient',item['example_value'],'exhaustive_m4_error',item['m4_absolute_error'])
    print('Certified g, phase, prefix rank, suffix rank, observable rank')
    for ex in result['exact_rank']['certificates']:
        print(ex['g'],ex['phase'],ex['prefix'],ex['suffix'],ex['rank'])
    print('Numerical g, phase, c, rank, rank at 1% relative Frobenius error')
    for ex in result['numerical_rank']['tests']:
        print(ex['g'],ex['phase'],ex['c'],ex['rank'],ex['rank_at_1pct_relative_frobenius'])


if __name__=='__main__':
    main()
