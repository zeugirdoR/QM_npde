"""Two-flag walk for a single KDE mean with reversible indexed access.
Classical exact state simulation. No eigenstate or phase outcome is selected.
"""
from math import pi,sin,sqrt,log,ceil,factorial
import numpy as np
from scipy.linalg import schur
from droplet import Droplet
rng=np.random.default_rng(714281)
had=np.array([[1.,1.],[1.,-1.]])/sqrt(2.)

def params(n,order):
    q=n.bit_length()-1
    assert 2**q==n and n>=2
    gap=sin(pi/(q+1))**2
    radius=sqrt(gap)/4
    h=radius/(2*order)
    w=np.array([(-1)**(j+1)*factorial(order)**2/(j*factorial(order-j)*factorial(order+j))
                for j in range(1,order+1)])
    return gap,h,w

def system(k):
    n=len(k)
    q=n.bit_length()-1
    assert 2**q==n and n>=2 and min(k)>=0 and max(k)<=1
    rot=had@np.diag([1,np.exp(-2j*pi/(q+1))])@had
    V=np.ones((1,1))
    for _ in range(q): V=np.kron(V,rot)
    eye=np.eye(n)
    H0=(2*eye-V-V.conj().T)/4
    B0=np.block([[eye+V,eye-V],[eye-V,eye+V]])/2
    s=np.diag(np.sqrt(k))
    c=np.diag(np.sqrt(1-k))
    B1=np.block([[c,-s],[s,c]])
    z=np.zeros_like(B0)
    B=np.block([[B0,z],[z,B1]])
    # Indices are path, signal, row. Both diagonal sign gates act on flags alone.
    phase_p=np.repeat([1.,-1.,-1.,-1.],n)
    phase_b=np.repeat([1.,-1.,1.,-1.],n)
    u=np.r_[np.ones(n)/np.sqrt(n),np.zeros(3*n)]
    def build(x):
        A=B@np.kron(np.array([[1,-x],[x,1]])/sqrt(1+x*x),np.eye(2*n))
        J=A.conj().T@(phase_b[:,None]*A)
        W=phase_p[:,None]*J
        reduced=(H0+x*x*np.diag(k))/(1+x*x)
        assert np.linalg.norm((eye-J[:n,:n])/2-reduced)<2.e-12
        assert np.linalg.norm(W.conj().T@W-np.eye(4*n))<2.e-11
        return W,reduced,u
    return build

def exact_test(k,order=4):
    n=len(k)
    build=system(k)
    _,h,w=params(n,order)
    angles=[]
    overlap=1.
    for j in range(1,order+1):
        W,L,u=build(h*j)
        lam,v=np.linalg.eigh(L)
        theta=np.arcsin(sqrt(max(0.,lam[0])))
        angles.append(theta)
        ov=abs(np.vdot(v[:,0],u[:n]))**2
        overlap=min(overlap,ov)
        # Ground-plane spectral identity on the full walk. Diagnostics only.
        state=np.r_[v[:,0],np.zeros(3*n)]
        assert np.linalg.norm((W+W.conj().T)@state-2*np.cos(2*theta)*state)<2.e-10
    estimate=np.clip(2*np.dot(angles,w)/h,0,1)**2
    return estimate,overlap

def qpe_law(W,u,T):
    # A Schur basis keeps all spectral weights, including any degeneracies.
    R,Z=schur(W,output='complex')
    phase=np.angle(np.diag(R))/(2*pi)
    weights=np.abs(Z.conj().T@u)**2
    assert abs(weights.sum()-1)<1.e-12
    # Each label is included, with both eigenphase signs and all side lobes.
    y=np.arange(T)/T
    probs=np.zeros(T)
    for p,mass in zip(phase,weights):
        z=(p-y+.5)%1-.5
        probs+=mass*(np.sinc(T*z)/np.sinc(z))**2
    assert abs(probs.sum()-1)<2.e-9
    return probs/probs.sum()

def run_qpe(k,order,repeat,Ts,trials,delta=.05):
    n=len(k)
    build=system(k)
    _,h,w=params(n,order)
    counts={T:np.zeros(trials) for T in Ts}
    for j,c in enumerate(w,1):
        W,L,u=build(h*j)
        for T in Ts:
            prob=qpe_law(W,u,T)
            if T==Ts[0]:
                # Independent full inverse-Fourier transform check on every time state.
                psi=np.empty((T,len(u)),complex)
                psi[0]=u
                for time in range(1,T): psi[time]=W@psi[time-1]
                direct=np.sum(np.abs(np.fft.fft(psi,axis=0)/T)**2,axis=1)
                assert max(abs(direct-prob))<1.e-11
            m=rng.choice(T,size=(trials,repeat),p=prob)
            angle=pi*np.minimum(m,T-m)/T
            counts[T]+=2*c*np.median(angle,axis=1)/h
    for T,roots in counts.items():
        est=np.clip(roots,0,1)**2
        e=abs(est-k.mean())
        # Each of T-1 walk steps calls A and A dagger. Each calls LOAD and inverse.
        touches=4*order*repeat*(T-1)
        print(f'{T:6d} {touches:10d} {np.median(e):.7g} {np.quantile(e,.95):.7g} {np.mean(e<=delta):.6f}')
def safe_budget(n,delta,zeta=.05):
    # Target root-mean amplitude error delta and failure probability zeta.
    order=1
    while True:
        H=sum(1/j for j in range(1,order+1))
        if 8*order*H*4**(-order)<=delta/2: break
        order+=1
    _,h,w=params(n,order)
    T=1<<ceil(np.log2(4*pi*H/(h*delta)))
    p=(1-1/63**2)*8/pi**2
    R=ceil(log(order/zeta)/(2*(p-.5)**2))
    if R%2==0:R+=1
    return order,T,R,4*order*R*(T-1)
def data(n):
    # Real continuous, correlated, unequal density values. Common full metric.
    X=rng.normal(size=(n,3))
    X[:,1]+=.6*X[:,0]
    S=6*np.array([[1.,.6,0],[.6,1.36,0],[0,0,.8]])
    return Droplet(X,S).scores(np.array([.25,-.3,.1]))
if __name__=='__main__':
    print('Exact phases on complete 4n-dimensional walks, 4-node derivative')
    print('n case mean absolute-error minimum-plane-weight')
    for n in [8,32,64]:
        for name,k in [('regular',data(n)),('one',np.eye(1,n).ravel()),('all',np.ones(n))]:
            z,ov=exact_test(k)
            print('%2d %7s %.10g %.7g %.10f'%(n,name,k.mean(),abs(z-k.mean()),ov))
            assert abs(z-k.mean())<1.e-8 and ov>1-1/63**2
    print('All-phase measurements, 4000 repeats of full experiment, median of 9 per node, order=2')
    for k in [data(32),np.eye(1,32).ravel(),np.zeros(32)]:
        print('mean',k.mean())
        print('T   oracle-touches  median-|error|  95pct-|error|  fraction <= .05')
        run_qpe(k,2,9,[256,1024,4096,16384],4000)
    print('Conservative sufficient gate budgets n, root tolerance, m T R row touches')
    for n in [32,2**20,2**40]:
        for delta in [.05,.005]:
            print(n,delta,*safe_budget(n,delta))
