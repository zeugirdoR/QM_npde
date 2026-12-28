"""Reproducible design check for an 8x8 double-well pilot, using only NumPy.

A "contact" is one exposure to the unknown phase for duration tau. A coherent
Ramsey hold of duration k*tau costs k such exposures. Budget is per well.
Single-pulse rotations and their errors are additional hardware costs. Every
shot is counted. These ideal and stylized noisy simulations are not MPQ data.
"""
import numpy as np

PI = np.pi
X = np.array([[0, 1],[1, 0]],complex)
Y = np.array([[0,-1j],[1j,0]],complex)
Z = np.diag([1.,-1.])
B = (-np.sqrt(2)*X+Z)/np.sqrt(3)

def profile(side=8):
    x,y=np.meshgrid((np.arange(side)+.5)/side,(np.arange(side)+.5)/side)
    return .19*np.cos(2*PI*x)+.16*np.sin(2*PI*y)+.11*np.cos(2*PI*(x+y))

def pair(h,k):
    omega=np.arccos((h-1)/2)
    s=np.sqrt((1-h)/2)
    beta=(2*s+np.sqrt((1+h)/2))/np.sqrt(3*(1+s*s))
    return np.cos(k*omega),beta*np.sin(k*omega)

def check():
    rx=np.cos(PI/8)*np.eye(2)-1j*np.sin(PI/8)*X
    py=np.array([1,1j])/np.sqrt(2)
    err=0.
    for h in np.linspace(-.5,.5,65):
        theta=np.arccos(h)
        w=rx@np.diag(np.exp(-.5j*theta*np.array([1,-1])))@rx
        for k in (1,2,4,8):
            u=np.linalg.matrix_power(w,k)@py
            obs=[np.vdot(u,A@u).real for A in (Y,B)]
            err=max(err,np.max(np.abs(np.array(obs)-pair(h,k))))
    assert err<1e-12
    print('Logical cycle verification, maximum discrepancy %.3g'%err)

def benchmark(trials=1000,side=8,decay=0.,seed=23,depth=3):
    h=profile(side)
    schedule=[(1<<j,24+8*(depth-j)) for j in range(depth+1)]
    budget=2*sum(k*n for k,n in schedule)
    if depth==3: assert budget==896
    rng=np.random.default_rng(seed)
    def read(mean,n,k):
        p=np.clip((1+(1-decay)**k*mean)/2,0,1)
        return 2*rng.binomial(n,p,size=(trials,)+h.shape)/n-1
    def fit(kind):
        if kind=='fresh':
            return read(h,budget,1)/(1-decay)
        theta=np.arccos(h)
        phase=np.pi/2 if kind=='ramsey' else 2*PI/3
        cost=0
        for k,n in schedule:
            c,s=(np.cos(k*theta),np.sin(k*theta)) if kind=='ramsey' else pair(h,k)
            x,y=read(c,n,k),read(s,n,k)
            # atan2(0,0)=0 fixes all ties, without removing a trial.
            a=np.arctan2(y,x)
            phase=(a+2*PI*np.rint((k*phase-a)/(2*PI)))/k
            cost+=2*k*n
        assert cost==budget
        return np.cos(phase) if kind=='ramsey' else 1+2*np.cos(phase)
    print('Loss per exposure %.1f%%, %s sites, %d exposures/site, %d maps'%
          (100*decay,h.size,budget,trials))
    for kind in ['fresh','repeated','ramsey']:
        estimated=np.clip(fit(kind),-.5,.5)
        error=np.mean(abs(estimated-h),axis=(1,2))
        print('%-10s mean absolute error %.6f  SE %.6f'%
              (kind,error.mean(),error.std(ddof=1)/np.sqrt(trials)))

if __name__=='__main__':
    check()
    benchmark()
    benchmark(decay=.01,seed=24)
    benchmark(depth=4,seed=25)
    benchmark(depth=4,decay=.01,seed=26)
