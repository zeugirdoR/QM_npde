"""A distinct sensing experiment. Fixed Ramsey data, every outcome included.
The count Q is time in elementary source intervals. No squeeze is used here.
"""
import numpy as np
def score(t):
    return 3/np.pi*(1-.5*np.sqrt((1-t)/(1+t)))**2

def draw(rng,mean,n):
    return 2*rng.binomial(n,np.clip(.5*(1+mean),0,1))/n-1.

def ramsey(rng,alpha,J,coherence=np.inf):
    records=[]
    budget=0
    for j in range(J+1):
        k=2**j
        shots=64+36*(J-j)
        visibility=np.exp(-k/coherence)
        c=draw(rng,visibility*np.cos(k*alpha),shots)
        s=draw(rng,visibility*np.sin(k*alpha),shots)
        records.append((k,np.arctan2(s,c)))
        budget+=2*k*shots
    # The entire set of measurements has already been collected.
    angle=np.zeros_like(alpha)
    for k,wrapped in records:
        angle+=(np.remainder(wrapped-k*angle+np.pi,2*np.pi)-np.pi)/k
    return .5*np.clip(angle,-.5,.5),budget

def rms(x):
    return np.mean(x*x)**.5

if __name__=='__main__':
    rng=np.random.default_rng(18534)
    alpha=rng.uniform(-.5,.5,20000)
    t=.5*alpha
    print('20000 trials per row, uniform alpha, score RMS with no discarded trials')
    print('J     Q     coherent   one-pass    coherence=64    classical labels')
    for J in [2,4,6,8,10,12]:
        tc,Q=ramsey(rng,alpha,J)
        tn,Qn=ramsey(rng,alpha,J,64.)
        assert Qn==Q
        tp=np.clip(.5*np.arcsin(draw(rng,np.sin(alpha),Q)),-.25,.25)
        # Separate classical labels drawn from p=.5+t provide a separate
        # classical baseline for population inference.
        tl=np.clip(rng.binomial(Q,.5+t)/Q-.5,-.25,.25)
        errors=[rms(score(a)-score(t)) for a in (tc,tp,tn,tl)]
        print('%2d %8d  %.7g  %.7g  %.7g  %.7g'%(J,Q,*errors))
