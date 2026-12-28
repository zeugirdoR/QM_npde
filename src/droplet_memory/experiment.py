"""Physical memory plus two-flag density query. No branch is postselected."""
from math import pi, sqrt, log, exp, log1p, expm1
import numpy as np
from router import lookup,H
from functools import reduce

WORDS=[1,5,9,15]
W=4
def kernel(y):
    # Two unsigned two-bit features, query (0,0), radius sqrt(10).
    d2=(y//4)**2+(y%4)**2
    return max(0.,1-d2/10)**2

def resources(n,w,T,m=2,reps=9):
    q=n.bit_length()-1
    h=T.bit_length()-1
    assert 2**q==n and 2**h==T
    path=q*(q-1)+2*q+2*q*w+w
    layers=4*(n-1)-2*q+w*(3*n-2)
    records=m*reps
    steps=records*(T-1)
    return dict(n=n,q=q,w=w,T=T,stored=n*w,routers=n-1,events=path,
        node_slots=layers,records=records,walk_steps=steps,lookups=2*steps,
        active=2*steps*path,scheduled=2*steps*layers,
        preparations=records*(q+h),inverse_qft=records*h*(h+1)//2,
        read_bits=records*h,record_events=2*(T-1)*path)

def mixer(n):
    q=n.bit_length()-1
    v=H@np.diag([1,np.exp(-2j*pi/(q+1))])@H
    V=reduce(np.kron,[v]*q)
    e=np.eye(n)
    B=np.block([[e+V,e-V],[e-V,e+V]])/2
    Z=np.diag(np.repeat([1.,-1.],n))
    return B.conj().T@Z@B

def signal(scores):
    # Ry^dagger Z Ry has this two-by-two block for each possible word.
    k=np.array(scores)
    c=np.diag(1-2*k)
    s=np.diag(-2*np.sqrt(k*(1-k)))
    return np.block([[c,s],[s,-c]])

def walk(node,words=WORDS,w=W,offset=0.,compiled=True):
    n=len(words)
    if compiled:
        # Basis order path, signal, address, word. Retain the word throughout.
        D=1<<w
        U=lookup(words,w,offset)
        m0=np.kron(mixer(n),np.eye(D))
        S=signal([kernel(y) for y in range(D)])
        S4=S.reshape(2,D,2,D)
        Sfull=np.einsum('iajb,kl->ikajlb',S4,np.eye(n)).reshape(2*n*D,2*n*D)
        F=np.kron(np.eye(2),U)
        m1=F.conj().T@Sfull@F
    else:
        D=1
        m0=mixer(n)
        m1=signal([kernel(y) for y in words])
    # One read/unread pair around the word-dependent operation. The address
    # mixer runs after the word is erased. Unselected phase controls use U†U.
    zeros=np.zeros_like(m0)
    B=np.block([[m0,zeros],[zeros,m1]])
    rot=np.kron(np.array([[1,-node],[node,1]])/sqrt(1+node**2),np.eye(2*n*D))
    P=np.repeat([1,-1,-1,-1],n*D)
    A=P[:,None]*(rot.T@B@rot)
    start=np.zeros(4*n*D,complex)
    start[:n*D:D]=1/sqrt(n)
    assert np.linalg.norm(A.conj().T@A-np.eye(len(A)))<2.e-11
    return A,start

def transform(A,u,T):
    # Orthogonal time labels have equal amplitudes before the final QFT.
    history=np.empty((T,len(u)),complex)
    history[0]=u
    for t in range(1,T): history[t]=A@history[t-1]
    amp=np.fft.fft(history,axis=0)/T
    probs=np.sum(np.abs(amp)**2,axis=1)
    assert abs(probs.sum()-1)<5.e-10
    return probs/probs.sum(),np.linalg.norm(history[-1].reshape(-1,16)[:,1:])**2 if len(u)>16 else 0.

def laws(T,offset=0.):
    n=len(WORDS)
    q=n.bit_length()-1
    delta=np.sin(pi/(q+1))/16
    result=[]
    for j in (1,2):
        A,u=walk(delta*j,offset=offset)
        prob,leak=transform(A,u,T)
        if offset>0 and j==1:
            print('At first node, word leakage probability after last walk power',leak)
        if offset==0:
            B,v=walk(delta*j,compiled=False)
            # All clean columns must match. Cross terms into other words vanish.
            assert np.linalg.norm(A[:,::16]-np.kron(B,np.eye(16)[:,0:1]))<2.e-12
            ref,_=transform(B,v,T)
            print(' T',T,'node',j,'TV vs abstract',.5*np.abs(ref-prob).sum(),'word leakage',leak)
            assert max(abs(prob-ref))<1.e-9
        result.append(prob)
    return delta,result

def trials(delta,law,rng,survive=1.,reps=9,samples=20000):
    # Predeclare a zero phase label if a record is erased, with no retries.
    # For independent erasures this mixture is the exact unconditional law.
    T=len(law[0])
    root=np.zeros(samples)
    missed=0
    for weight,p in zip([2/3,-1/12],law):
        idx=rng.choice(T,p=p,size=(samples,reps))
        loss=rng.random(idx.shape)>=survive
        missed+=loss.sum()
        idx[loss]=0
        angles=pi*np.minimum(idx,T-idx)/T
        root+=2*weight*np.median(angles,axis=1)/delta
    est=np.clip(root,0.,1.)**2
    truth=np.mean([kernel(y) for y in WORDS])
    err=np.abs(est-truth)
    return np.mean(est),np.mean(err<=.05),np.mean(err**2)**.5,missed

def run():
    rng=np.random.default_rng(16274)
    a=np.mean([kernel(y) for y in WORDS])
    print('rows',WORDS,'scores',list(map(kernel,WORDS)),'mean',a,'density',3*a/(10*pi))
    for n,w in [(4,4),(32,24),(2**20,128)]:
        R=resources(n,w,4096)
        print(R)
        print('event loss for .9 intact record',-expm1(log(.9)/R['record_events']))
    print('T, mean, fraction within .05, RMS error, erased records')
    for T in [128,512,1024,2048,4096]:
        delta,law=laws(T)
        print(T,*trials(delta,law,rng))
    R=resources(4,4,4096)
    print('p per event, complete record fraction, mean, success, RMS error, lost of 360000')
    for p in [1.e-7,1.e-6,2.e-6,3.e-6,5.e-6,1.e-5]:
        survive=exp(R['record_events']*log1p(-p))
        print(p,survive,*trials(delta,law,rng,survive))
    print('Calibrated inverse of imperfect leaf contact. Offset in rad, mean, success, RMS error, lost')
    for e in [.01,.05,.10,.20,.40,.80,pi]:
        delta,law=laws(4096,e)
        print(e,*trials(delta,law,rng))
if __name__=='__main__': run()
