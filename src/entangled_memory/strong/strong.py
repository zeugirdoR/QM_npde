"""Strong fixed-pulse open chain. Use one numerical thread for this experiment."""
import os
for var in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS'):
    os.environ[var] = '1'
import numpy as np
from math import sqrt, comb
from pathlib import Path
import json

def settings(K):
    # Site zero is the leftmost (most significant) bit. Open boundaries.
    j=np.arange(K)
    theta=1+((7*j+2)%5)/10 + np.exp2(-j)/50
    h=(11+(13*j+7)%31)/37
    J=(31+(11*j[:-1]+3)%17)/56
    return theta,h,J

def single(theta,bit):
    a=-(2*int(bit)-1)*theta/2.
    return np.array([[np.cos(a),-np.sin(a)],[np.sin(a),np.cos(a)]],complex)

def kron(block):
    out=np.ones((1,1),complex)
    for mat in block:out=np.kron(out,mat)
    return out

def dense_parts(K):
    theta,h,J=settings(K)
    words=np.arange(1<<K)
    spins=1.-2.*((words[None,:]>>np.arange(K-1,-1,-1)[:,None])&1)
    E=h@spins+J@(spins[:-1]*spins[1:])
    return theta,np.exp(-1j*E),.5*(1+spins.mean(axis=0))

def channel(K,p):
    theta,D,A=dense_parts(K)
    u=[D[:,None]*kron([single(t,b) for t in theta]) for b in (0,1)]
    M=1<<K
    C=sum(mass*np.kron(U.conj(),U) for mass,U in zip((1-p,p),u))
    # Column-major vectorization. Remove the identity eigenvector.
    I=np.eye(M).ravel(order='F')/np.sqrt(M)
    assert np.max(abs(C@I-I))<1.e-12 and np.max(abs(I@C-I))<1.e-12
    T=C-np.outer(I,I)
    norms={}
    for t in (1,2,16):
        norms[t]=float(np.linalg.svd(np.linalg.matrix_power(T,t),compute_uv=False)[0])
    assert abs(norms[1]-1)<1.e-10 and norms[2]<1
    v=np.full(M*M,1./M,complex)
    predictions={}
    for n in range(1,65):
        v=C@v
        if n in (1,4,16,64):
            m=A@v[::M+1]
            assert abs(m.imag)<1.e-10
            predictions[n]=float(m.real)
    # Compare the exact ensemble computation against all 16 length-four streams.
    cross=Exact(K)
    avg=0.
    for word in range(16):
        z=[(word>>j)&1 for j in range(4)]
        _,q=cross.run(z)
        avg+=q*p**sum(z)*(1-p)**(4-sum(z))
    assert abs(avg-predictions[4])<1.e-12
    comm=np.linalg.norm(u[0]@u[1]-u[1]@u[0])/np.sqrt(M)
    return dict(K=K,p=p,commutator=float(comm),norms=norms,predictions=predictions)

class Exact:
    """Exact vector evolution by tensor product blocks and diagonal phases."""
    def __init__(self,K):
        self.K=K
        theta,self.D,self.A=dense_parts(K)
        self.units=[[kron([single(t,b) for t in theta[j:j+3]])
                     for j in range(0,K,3)] for b in (0,1)]
    def run(self,z):
        ket=np.full(1<<self.K,2.**(-self.K/2),complex)
        for b in z:
            for U in self.units[b]:
                ket=(U@ket.reshape(len(U),-1)).T.copy()
            ket=ket.ravel()*self.D
        assert abs(1.-np.linalg.norm(ket))<1.e-10
        return ket,float(self.A@(abs(ket)**2))

def tebd(K,z,cap):
    """Canonical MPS sweep alternates direction. No reference state or table."""
    theta,h,J=settings(K)
    P=[np.diag(np.exp(-1j*v*np.array([1.,-1.]))) for v in h]
    W=[[p@single(t,b) for p,t in zip(P,theta)] for b in (0,1)]
    Z=np.exp(-1j*J[:,None,None,None]*np.array([1.,-1.,-1.,1.]).reshape(1,1,4,1))
    A=[np.ones((1,2,1),complex)/sqrt(2) for _ in range(K)]
    for t,b in enumerate(z):
        A=[u@x for u,x in zip(W[b],A)]
        right=t%2==0
        for j in (range(K-1) if right else range(K-2,-1,-1)):
            L,R=A[j],A[j+1]
            l,r=L.shape[0],R.shape[2]
            pair=L.reshape(l*2,-1)@R.reshape(-1,r*2)
            pair.reshape(l,4,r)[:] *= Z[j]
            U,s,V=np.linalg.svd(pair,full_matrices=False)
            k=min(cap,len(s))
            s=s[:k]/np.linalg.norm(s[:k])
            if right:
                A[j]=U[:,:k].reshape(l,2,k)
                A[j+1]=(s[:,None]*V[:k]).reshape(k,2,r)
            else:
                A[j]=(U[:,:k]*s).reshape(l,2,k)
                A[j+1]=V[:k].reshape(k,2,r)
    # Direct contraction of the predicted fraction of zeros.
    norm=np.ones((1,1),complex)
    total=np.zeros((1,1),complex)
    for site in A:
        u,v=site[:,0,:],site[:,1,:]
        a=u.conj().T@norm@u
        norm=a+v.conj().T@norm@v
        total=u.conj().T@total@u+v.conj().T@total@v+a
    assert abs(norm.item()-1)<1.e-10
    return A,float(total.item().real/K)

def full(A):
    # Only used by the scorer for the separate global-fidelity test.
    X=np.ones((1,1),complex)
    for site in A:X=(X@site.reshape(site.shape[0],-1)).reshape(-1,site.shape[2])
    return X.ravel()

def bernoulli_H(p,q):
    return np.hypot(np.sqrt(p)-np.sqrt(q),np.sqrt(1-p)-np.sqrt(1-q))/sqrt(2.)

def cases(K,streams):
    engine=Exact(K)
    rows=[]
    for p,rep,z in streams:
        ket,q=engine.run(z)
        s=np.linalg.svd(ket.reshape(1<<(K//2),-1),compute_uv=False)**2
        w=s[s>0]
        row=dict(p=p,K=K,rep=rep,q=q,
                 entropy=float(-w@np.log2(w)),rank99=int(1+np.searchsorted(s.cumsum(),.99)),
                 H=float(bernoulli_H(p,q)),empirical=float(np.mean(z)),
                 empiricalH=float(bernoulli_H(p,np.mean(z))))
        for cap in (4,8):
            sites,pred=tebd(K,z,cap)
            approx=full(sites)
            assert abs(engine.A@(abs(approx)**2)-pred)<1.e-10
            fid=abs(np.vdot(ket,approx))**2
            row[str(cap)]=dict(pred=pred,fidelity=float(fid),error=abs(pred-q))
            if K==6 and cap==8:
                assert np.max(abs(approx-ket))<1.e-10
        rows.append(row)
    return rows

def report(rows):
    print('K  median S    median r99 (range)   q[p=.2] q[p=.8]   H(pred) H(freq)   MAE(.5)  MAE(4)  MAE(8)    median F4   median F8')
    for K in range(6,17,2):
        r=[x for x in rows if x['K']==K]
        ranks=[x['rank99'] for x in r]
        means=[np.mean([x['q'] for x in r if x['p']==p]) for p in (.2,.8)]
        print('%2d   %6.3f    %6.1f (%3d to %3d) '%(K,np.median([x['entropy'] for x in r]),np.median(ranks),min(ranks),max(ranks)),
              ' '.join('%7.4f'%val for val in [*means,np.mean([x['H'] for x in r]),np.mean([x['empiricalH'] for x in r]),
                   np.mean([abs(x['q']-.5) for x in r]),*[np.mean([x[str(c)]['error'] for x in r]) for c in (4,8)]]),
              '   '.join('%.4g'%np.median([x[str(c)]['fidelity'] for x in r]) for c in (4,8)),flush=True)

def main():
    ch=[channel(K,p) for K in (2,3,4) for p in (.2,.8)]
    for c in ch:
        print('K=%d, p=%.1f commutator %.4f   s2(C^2), s2(C^16) %.10f %.7f   E q at n=1,4,16,64'%(
            c['K'],c['p'],c['commutator'],c['norms'][2],c['norms'][16]),
            ' '.join('%.8f'%v for v in c['predictions'].values()),flush=True)
    rng=np.random.default_rng(701924)
    streams=[(p,r,(rng.random(64)<p).astype(int)) for p in (.2,.8) for r in range(24)]
    p=.2
    Hfreq=sum(comb(64,j)*p**j*(1-p)**(64-j)*bernoulli_H(p,j/64) for j in range(65))
    print('48 independent 64-bit streams, 24 per bias, shared across K. Exact expected H for empirical frequency',Hfreq)
    rows=[]
    for K in range(6,17,2):
        rows.extend(cases(K,streams))
    report(rows)
    Path(__file__).with_name('strong.json').write_text(json.dumps(dict(channel=ch,rows=rows),indent=1))
    print('PASS')

if __name__=='__main__':main()
