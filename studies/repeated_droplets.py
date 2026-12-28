#!/usr/bin/env python3
"""No-postselection Droplet checks. Python 3 + NumPy, no external data.
All outcomes are classical simulations of specified ideal/noisy readout laws.
Run python3 repeated_droplets.py. Set --quick for a short smoke test.
"""
import sys
from itertools import product
import numpy as np

X = np.array([[0.,1.],[1.,0.]])
Y = np.array([[0.,-1j],[1j,0.]])
Z = np.diag([1.,-1.])
W_AXIS = (-np.sqrt(2)*X+Z)/np.sqrt(3)
PI = np.pi

def exact_readouts(h, k):
    """Mean Y and tilted-axis readings after k cycles. h = cos(theta)."""
    omega = np.arccos((h-1)/2)
    c, s = np.sqrt((1+h)/2), np.sqrt((1-h)/2)
    beta = (2*s+c)/np.sqrt(3*(1+s*s))
    return np.cos(k*omega), beta*np.sin(k*omega)

def verify_sensor():
    """Independent full two-particle check including preparation and decoding."""
    eye=np.eye(2)
    rot=np.cos(PI/8)*eye-1j*np.sin(PI/8)*X
    cx=np.eye(4)[[0,1,3,2]]
    # Logical basis: 0_L = 11, 1_L = 00. Decode to physical site one.
    enc=np.eye(4)[:,[3,0]]
    rx=cx@np.kron(rot,eye)@cx
    initial=enc@np.array([1,1j])/np.sqrt(2)
    xp=enc@np.array([1,1])/np.sqrt(2)
    err=0.
    for theta in np.linspace(PI/3,2*PI/3,81):
        contact=np.diag([1,1,1,np.exp(-1j*theta)])
        gate=rx@contact@rx
        row=enc.T@gate@xp
        err=max(err,abs(np.vdot(row,X@row).real-np.cos(theta)))
        for k in [1,2,3,4,8,16,32,64,128,256]:
            state=enc.T@np.linalg.matrix_power(gate,k)@initial
            obs=np.array([np.vdot(state,O@state).real for O in [Y,W_AXIS]])
            err=max(err,np.max(abs(obs-exact_readouts(np.cos(theta),k))),
                    abs(np.linalg.norm(state)-1))
    assert err<3e-12
    h=np.linspace(-.5,.5,100001)
    beta=(2*np.sqrt((1-h)/2)+np.sqrt((1+h)/2))/np.sqrt(3*(1+(1-h)/2))
    print('Full gate checks: max error %.3g; minimum beta %.9f'%(err,beta.min()))

def profile(t):
    """One nonparametric response with both smooth parts and corners."""
    return .26*np.sin(2*PI*t)+.14*np.cos(6*PI*t)+.08*(4*abs((5*t)%1-.5)-1)

def centers(J):
    return (np.arange(J)+.5)/J

def smooth(v):
    return (9*np.roll(v,1,-1)+16*v+9*np.roll(v,-1,-1))/34

def finish(v):
    return np.clip(smooth(v),-.5,.5)

def reps(depth,j):
    return 24+8*(depth-j)

def budget(D,J):
    return 2*J*sum((1<<j)*reps(D,j) for j in range(D+1))

def scan(rng,D,J,trials,decay=0.):
    """Every recorded +/- outcome is counted, including ties and unwrap errors."""
    h=profile(centers(J))
    omega=np.full((trials,J),2*PI/3)
    charged=0
    for j in range(D+1):
        k=1<<j; n=reps(D,j)
        visibility=(1-decay)**k
        cos_k,sin_k=exact_readouts(h,k)
        def measure(mean):
            p=np.clip((1+visibility*mean)/2,0,1)
            return 2*rng.binomial(n,p,size=(trials,J))/n-1
        c=measure(cos_k); s=measure(sin_k)
        phase=np.arctan2(s,c)
        # atan2(0,0) = 0, an explicit deterministic rule for a double tie.
        omega=(phase+2*PI*np.rint((k*omega-phase)/(2*PI)))/k
        charged+=2*n*k*J*trials
    assert charged==trials*budget(D,J)
    return finish(1+2*np.cos(omega))

def capped(rng,Q,D,J,trials,decay=.01):
    """Cap the coherent run at 32 pulses. Spend the balance at the longest scale.
    Earlier powers unwrap phase; residual contacts are added to k=1.
    """
    H=min(D,5)
    kmax=1<<H
    J=min(J,round(8*kmax*((1<<D)/kmax)**(2/3)))
    # Use a symmetric number at both axes. Distribute spare pairs over sites.
    spare=(Q-budget(H,J))//2
    assert spare>=0
    sites=np.arange(J)
    h=profile(centers(J))
    omega=np.full((trials,J),2*PI/3)
    charged=0
    for j in range(H+1):
        k=1<<j
        n=np.full(J,reps(H,j))
        if j==H:
            extra=spare//k
            n+=extra//J+(sites<extra%J).astype(int)
        if j==0:
            n+=((sites<spare%kmax)).astype(int)
        c0,s0=exact_readouts(h,k)
        def read(mean):
            prob=(1+(1-decay)**k*mean)/2
            return 2*rng.binomial(n,prob,size=(trials,J))/n-1
        c=read(c0); s=read(s0)
        phase=np.arctan2(s,c)
        omega=(phase+2*PI*np.rint((k*omega-phase)/(2*PI)))/k
        charged+=2*n.sum()*k
    assert charged==Q
    # Refine the final angle with the known geometrical beta(h), using only
    # estimated h. The common visibility cancels. Retain even double ties.
    for _ in range(3):
        v=np.clip(1+2*np.cos(omega),-.5,.5)
        beta=(2*np.sqrt((1-v)/2)+np.sqrt((1+v)/2))/np.sqrt(3*(1+(1-v)/2))
        phase=np.arctan2(s/beta,c)
        omega=(phase+2*PI*np.rint((kmax*omega-phase)/(2*PI)))/kmax
    return finish(1+2*np.cos(omega)),J


def single(rng,Q,J,trials,decay=0.):
    """All Q interactions counted. Measure X on a fresh +X probe at each site."""
    n=np.full(J,Q//J)
    n[np.arange(Q%J)]+=1
    assert n.sum()==Q and n.min()>=1
    p=(1+(1-decay)*profile(centers(J)))/2
    means=(2*rng.binomial(n,p,size=(trials,J))/n-1)/(1-decay)
    return finish(means)

def errors(v):
    # L1 of the full joint density equals the mean absolute error in h.
    J=v.shape[1]; grid=profile(centers(64*J)).reshape(J,64)
    return np.mean([np.abs(v-x).mean(axis=1) for x in grid.T],axis=0)

def report(e):
    return '%.7f (%.7f)'%(e.mean(),e.std(ddof=1)/np.sqrt(len(e)))

def benchmark(quick):
    reps_test=20 if quick else 160
    pilot=12 if quick else 48
    print('Independent budget comparison. Columns: k_max, J, Q, single J, single error (se),')
    print('  coherent error (se), single 1% (se), coherent 1% (se), single noisy J, capped 1% (se), capped J.')
    for D in range(1,7 if quick else 10):
        K=1<<D; J=8*K; Q=budget(D,J)
        def baseline(decay):
            rng=np.random.default_rng(701+D+int(1e4*decay))
            def pilot_score(j):
                return errors(single(rng,Q,j,pilot,decay)).mean()
            candidates=[1<<a for a in range(3,min(13,D+7)) if 1<<a<=Q]
            selected=min(candidates,key=pilot_score)
            return selected,errors(single(rng,Q,selected,reps_test,decay))
        j0,b0=baseline(0)
        j1,b1=baseline(.01)
        e=errors(scan(np.random.default_rng(437+D),D,J,reps_test))
        en=errors(scan(np.random.default_rng(356+D),D,J,reps_test,.01))
        capped_fit,jcap=capped(np.random.default_rng(772+D),Q,D,J,reps_test)
        caperr=errors(capped_fit)
        print(K,J,Q,j0,report(b0),report(e),report(b1),report(en),j1,report(caperr),jcap,flush=True)

def tree_test():
    """Compare full tree state amplitudes to the proposed joint density.
    W is the string of edge differences on a path; each w has exactly two lifts.
    """
    worst=0.
    for n in [2,3,4,5]:
        M=1<<n; words=((np.arange(M)[:,None]>>np.arange(n))&1)
        wt=words.sum(axis=1)
        px=.25**wt*.75**(n-wt)
        w=(words[:,1:]^words[:,:-1])@(1<<np.arange(n-1))
        lifts=np.zeros((M,M//2))
        lifts[np.arange(M),w]=1
        H=(1-2*((words@words.T)%2))/np.sqrt(M)
        q=np.array([np.where((w==j)&(words[:,0]==0))[0][0] for j in range(M//2)])
        for h in [.25,.4,.5,1.]:
            total=score=0.
            for i,x in enumerate(words):
                p=np.zeros((M,M//2))
                for xi in [-1,1]:
                    phase=PI/2*(words@x)+xi*np.arccos(h)*words[:,0]
                    joint=H@((np.exp(1j*phase)/np.sqrt(M))[:,None]*lifts)
                    p+=px[i]*abs(joint)**2/2
                S=(wt[i]%2==0)*(1-2*((wt[:,None]+words[q]@x+wt[i]//2)%2))
                expected=px[i]*(1+h*S)/(M*(M//2))
                worst=max(worst,np.max(abs(p-expected)))
                total+=p.sum(); score+=(p*S).sum()
            worst=max(worst,abs(total-1),abs(score-(1+2.**(-n))*h/2))
    assert worst<1e-12
    print('Local tree: probability, normalization and signed signal max error %.3g'%worst)

def conditional_test():
    """Verify learning on observable continuous conditional densities.
    Small synthetic known contrasts test the statistics, not computational hardness.
    """
    rng=np.random.default_rng(781)
    s=np.array([-.9,-.7,.8,.95])
    mu=np.array([.30,.05,.45,.20])
    kappa=mu@(s*s)
    print('Conditional test: kappa %.6f; N, J, mean L1 (se)'%kappa)
    for N,J in [(512,16),(4096,32),(32768,64)]:
        e=[]
        for _ in range(120):
            sc=rng.choice(s,size=N,p=mu)
            t=rng.random(N)
            bit=lambda w: np.where(rng.random(N)<(1+w)/2,1,-1)
            b=bit(sc*2*t*(1-t))
            a1=bit(sc); a2=bit(sc)
            k=max(4/9,np.mean(a1*a2))
            r=J*np.bincount(np.floor(t*J).astype(int),weights=b*a1,minlength=J)/N
            fit=finish(r/k)
            u=centers(J*64).reshape(J,64)
            e.append(np.mean(abs(fit[:,None]-2*u*(1-u)))*(mu@abs(s)))
        print(N,J,report(np.array(e)))

if __name__=='__main__':
    verify_sensor()
    tree_test()
    conditional_test()
    benchmark('--quick' in sys.argv)
