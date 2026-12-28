"""Matrix product evaluation with one site per corresponding pair of address bits.
No register-size array is allocated by evolve(), phase() or sample()."""
import numpy as np,math,time
import overlap as o
from roots import fwht
def plus(A,B,alpha=1.,beta=1.):
    out=[np.concatenate([alpha*A[0],beta*B[0]],axis=2)]
    for a,b in zip(A[1:-1],B[1:-1]):
        x=np.zeros((a.shape[0]+b.shape[0],a.shape[1],a.shape[2]+b.shape[2]),complex)
        x[:a.shape[0],:,:a.shape[2]]=a;x[a.shape[0]:,:,a.shape[2]:]=b;out.append(x)
    out.append(np.concatenate([A[-1],B[-1]],axis=0))
    return out
def product(A,B):
    return [np.einsum('aib,cjd->acijbd',x,y).reshape(x.shape[0]*y.shape[0],4,-1) for x,y in zip(A,B)]
def wires(m,terms,walsh):
    # Each term is a binary address with a complex weight.
    out=None
    for addr,coeff in terms:
        W=[]
        for j in range(m):
            b=(int(addr)>>j)&1
            v=np.array([1,1-2*b])/np.sqrt(2) if walsh else np.array([1-b,b])
            W.append(v.astype(complex).reshape(1,2,1))
        W[0]*=coeff
        out=W if out is None else plus(out,W)
    return trim(out)
def right(A):
    B=A.copy()
    for j in range(len(B)-1,0,-1):
        a,d,b=B[j].shape
        Q,R=np.linalg.qr(B[j].reshape(a,-1).T,mode='reduced')
        B[j]=Q.T.reshape(-1,d,b);B[j-1]=B[j-1]@R.T
    return B
def trim(A):
    # Eliminate only singular values at the numerical noise floor. No fixed bond limit.
    B=right(A)
    for j in range(len(B)-1):
        a,d,b=B[j].shape
        u,s,v=np.linalg.svd(B[j].reshape(a*d,b),full_matrices=False)
        r=max(1,int(sum(s>2.e-13)))
        B[j]=u[:,:r].reshape(a,d,r)
        B[j+1]=np.tensordot(s[:r,None]*v[:r],B[j+1],axes=1)
    return B
def inner(A,B):
    r=np.ones((1,1))
    for x,y in zip(A,B):r=np.einsum('ab,aic,bid->cd',r,x.conj(),y,optimize=True)
    return r[0,0]
def adjacent(A):
    # Input index at output i is B(i). At bit 0, flip the bit, then add
    # +1 or -1 to the high part, remembering its signed carry separately on each arm.
    state=[(0,0)];out=[]
    for j,V in enumerate(A):
        n,_,m=V.shape;last=j==len(A)-1
        nxt=[(0,0)] if last else [(u,v) for u in (-1,0,1) for v in (-1,0,1)]
        w=np.zeros((len(state),n,4,len(nxt),m),complex)
        for k,(a,b) in enumerate(state):
            for i in range(4):
                x,y=divmod(i,2)
                if j==0:r,s,carry=1-x,1-y,(2*x-1,2*y-1)
                else:r,s,carry=(x+a)%2,(y+b)%2,((x+a)//2,(y+b)//2)
                pos=0 if last else nxt.index(carry)
                w[k,:,i,pos,:]=V[:,2*r+s,:]
        out.append(w.reshape(n*len(state),4,m*len(nxt)));state=nxt
    return out
def ondiag(A):
    return [x*np.array([1.,0.,0.,1.])[None,:,None] for x in A]
def contract_right(A,v):
    out=[]
    for x,y in zip(A,v):
        h=np.einsum('aijb,cjd->acibd',x.reshape(x.shape[0],2,2,-1),y.conj())
        out.append(h.reshape(x.shape[0]*y.shape[0],2,-1))
    return trim(out)
def evolve(v,name='wide'):
    I=product(v,v);state=I.copy()
    for j,t in o.sequence(name,len(v)):
        a,b=o.ab(t)
        if j=='B':state=trim(plus(state,adjacent(state),a,b))
        else:
            idx=j if isinstance(j,int) else 0
            V=state[idx];state[idx]=a*V+b*V[:,::-1,:]
    # Equality is preserved, so one diagonal correction suffices for all rounds.
    M=trim(plus(state,ondiag(plus(I,state,1,-1))))
    u=contract_right(M,v)
    c=inner(v,u)
    z=trim(plus(u,v,-2,2*c))
    return trim(plus(plus(M,product(z,v)),product(v,z)))
def phase(M,v,ids,theta):
    ref=wires(len(M),[(i,np.exp(1j*theta)/np.sqrt(len(ids))) for i in ids],False)
    arm=product(ref,v)
    return [right(plus(M,arm,.5,x*.5)) for x in (1.,-1.)]
def sample(B,rng):
    # B must be right canonical. Sample the two address bits at each site.
    f=np.ones(1,complex);i=j=0
    for k,A in enumerate(B):
        z=np.tensordot(f,A,axes=1)
        p=(abs(z)**2).sum(1)
        b=int(rng.choice(4,p=p/p.sum()))
        f=z[b]/np.sqrt(p[b]);i|=(b>>1)<<k;j|=(b&1)<<k
    return i,j
def dense(A):
    v=A[0][0]
    for x in A[1:]:v=np.tensordot(v,x,axes=1)
    if A[0].shape[1]==2:return v[...,0].T.ravel()
    m=len(A);axes=list(range(2*m-2,-1,-2))+list(range(2*m-1,0,-2))
    return v.reshape((2,)*(2*m)).transpose(axes).reshape(1<<m,-1)
def test():
    rng=np.random.default_rng(457302);errs=[]
    for m in (3,4,6,8):
        A=np.zeros(1<<m,complex);A[rng.choice(1<<m,4,replace=False)]=[2,-1j,3j,1]
        A/=np.linalg.norm(A);v=fwht(A)/np.sqrt(len(A))
        V=wires(m,[(int(i),A[i]) for i in np.flatnonzero(A)],True)
        for name in ('AB','BA','repeat','wide','wide_rev','wide_weak'):
            M=evolve(V,name);T=o.direct(v,o.sequence(name,m))
            errs.append(max(abs((dense(M)-T).ravel())))
            for t in (0,np.pi/2):
                r=np.zeros(len(v),complex);r[[1,4]]=np.exp(1j*t)/np.sqrt(2)
                for j,U in enumerate(phase(M,V,[1,4],t)):
                    errs.append(max(abs((dense(U)-(T+(-1)**j*np.outer(r,v))/2).ravel())))
    print(len(errs),'dense state/circuit branch comparisons, max amplitude discrepancy',max(errs),flush=True)
    assert max(errs)<1.e-10
    for m in [10,24,48,80]:
        for name in ('rank','three_buckets'):
            start=time.perf_counter()
            if name=='rank':V=wires(m,[(0,1/np.sqrt(2)),(1<<(m-1),1/np.sqrt(2))],False)
            else:
                keys=[int(''.join(map(str,rng.integers(0,2,size=m))),2) for _ in range(3)]
                V=wires(m,zip(keys,np.array([1,1j,-1])/np.sqrt(3)),True)
            M=evolve(V);B=right(M);U=phase(M,V,[0,1],np.pi/2)
            norm=np.linalg.norm(B[0])**2
            probs=[np.linalg.norm(a[0])**2 for a in U]
            assert abs(norm-1)<2.e-10 and abs(sum(probs)-1)<2.e-10
            t=int(rng.random()>=probs[0]);sampled=sample(U[t],rng)[0],t
            ex=[sample(B,rng) for _ in range(8)]
            if name=='rank':assert all(i^j in (0,1<<(m-1)) for i,j in ex)
            print('m',m,name,'max paired bond',max(x.shape[2] for x in M),'norm',round(norm,13),
                  'first joint',ex[0],'phase',sampled,'seconds',round(time.perf_counter()-start,4),flush=True)
if __name__=='__main__':test()
