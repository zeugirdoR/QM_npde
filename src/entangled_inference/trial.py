"""Predeclared 12-setting, two-station demonstration on simulated observations.
A score is produced for every scheduled attempt. No stop-on-success rule.
The trusted scorer alone can use the angle columns. The decoder sees two bits.
"""
import math
import numpy as np

def analyze(i,j,a,b,calibrated_scale,n_scheduled,levels=12):
    if levels!=12: raise ValueError("The classical bound here was checked for exactly 12 settings.")
    if not all(len(x)==n_scheduled for x in (i,j,a,b)): raise ValueError("Missing scheduled attempts")
    if any(not np.all((x==1)|(x==-1)) for x in (a,b)): raise ValueError("Use a local fair replacement for every missing outcome")
    if any(not np.all((x>=0)&(x<levels)&(x==x.astype(int))) for x in (i,j)): raise ValueError("Unknown setting")
    # No angles are used by the decoder.
    report=np.clip(calibrated_scale*a*b,-1,1)
    # Only the scorer computes truth after the reports are locked.
    c=np.cos(2*np.pi*(i-j)/levels)
    L=(report-c)**2
    bound=.5-(2/(levels*np.sin(np.pi/levels)))**4
    p=math.exp(-n_scheduled*max(0.,bound-L.mean())**2/8)
    return L.mean(),bound,p

if __name__=='__main__':
    n=20000
    levels=12
    gen=np.random.default_rng(311419)
    # These are synthetic design parameters. Lock the calibration independently.
    b0=.99
    V=.99
    eta=.98
    contrast=b0*V*eta**2
    scale=contrast/2
    i,j=gen.integers(0,levels,(2,n))
    t,p=2*np.pi*i/levels,2*np.pi*j/levels
    born=gen.random(n)<b0
    hitA=born&(gen.random(n)<eta)
    hitB=born&(gen.random(n)<eta)
    def sign(): return gen.choice([-1,1],n)
    print('Synthetic design. No recorded laboratory data.')
    print('attempts',n,'missing at least one sign',n-(hitA & hitB).sum(),'effective contrast',contrast)
    print('Full-pair ideal threshold and loss-model prediction',2*(2/(levels*np.sin(np.pi/levels)))**2,.5-contrast**2/4)
    # Missing outcomes are replaced at each station. No joint flag in decoder.
    for label,corr in [('entangled',np.cos(t-p)),('dephased',np.cos(t)*np.cos(p))]:
        a=sign()
        b=a*np.where(gen.random(n)<(1+V*corr)/2,1,-1)
        a=np.where(hitA,a,sign())
        b=np.where(hitB,b,sign())
        print(label,'MSE, classical optimum, one-sided bound',analyze(i,j,a,b,scale,n))
    # Divide the 12 angles into two aligned consecutive semicircles.
    a=np.where(i<levels//2,1,-1)
    b=np.where(j<levels//2,1,-1)
    print('classical MSE, classical optimum, one-sided bound',analyze(i,j,a,b,(2/(levels*np.sin(np.pi/levels)))**2,n))
