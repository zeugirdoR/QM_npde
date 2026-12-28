"""Matched-geometry controls for the conditional prediction-set experiment.
The same synthetic rows and split as check_inference.bands(). No tuning.
All kernels use the same component covariance. Only the displayed set
lengths use quadrature. Coverage always uses the calibrated score directly.
"""
import numpy as np
from scipy.spatial.distance import cdist
from scipy.special import beta
from droplet_inference import Droplet, PredictiveSet

def run():
    rng=np.random.default_rng(19247)
    p=3
    def draw(n):
        X=rng.uniform(-1,1,(n,p))
        y=2*rng.choice([-1.,1.],n)+.05*np.sin(np.pi*X[:,0]*X[:,1])+rng.uniform(-.05,.05,n)
        return np.column_stack([X,y])
    train,cal,test=draw(80),draw(399),draw(4000)
    s2=np.array([16*p]*p+[.3**2])/(p+1+6)
    k=40
    def components(m,X):
        r2=cdist(X/np.sqrt(s2[:-1]),train[:,:-1]/np.sqrt(s2[:-1]),'sqeuclidean')
        if m==0:
            return np.exp(-.5*r2),None
        a=p+1+2*m+2
        slack=np.maximum(0.,1-r2/a)
        assert np.min(slack)>0
        return slack**(m+.5),np.sqrt(slack*a*s2[-1])
    def scores(m,X,y):
        w,r=components(m,X)
        delta=y[:,None]-train[:,-1]
        if m==0:
            v=np.exp(-.5*delta**2/s2[-1])/np.sqrt(2*np.pi*s2[-1])
        else:
            v=np.maximum(0.,1-(delta/r)**2)**m/(r*beta(.5,m+1))
        return (w*v).sum(axis=1)/w.sum(axis=1)
    # Gaussian components all have sd < 0.1. Over 0.5 beyond any center,
    # even the largest component density is below the calibrated threshold.
    for m,name in enumerate(('Gaussian','Epanechnikov','Droplet')):
        cutoff=np.sort(scores(m,cal[:,:-1],cal[:,-1]))[k-1]
        assert cutoff>1.e-4
        accept=scores(m,test[:,:-1],test[:,-1])>=cutoff
        if m==2:
            model=Droplet(train,shape=np.diag(s2*(p+1+6)))
            assert np.isclose(PredictiveSet(model,cal).threshold,cutoff)
        gridlengths=[]
        # Compute on offsets from each band. Outside these bands density
        # is smaller than cutoff (Gaussian) or zero (compact kernels).
        for step in (.0005,.00025):
            grid=np.arange(-.6+step/2,.6,step)
            yy=np.r_[grid-2,grid+2]
            yy=yy[:,None]-train[:,-1]
            w,r=components(m,test[:100,:-1])
            if m==0:
                v=np.exp(-.5*yy**2/s2[-1])/np.sqrt(2*np.pi*s2[-1])
                lengths=np.sum(((w/w.sum(axis=1,keepdims=True))@v.T)>=cutoff,axis=1)*step
            else:
                lengths=[]
                for wi,ri in zip(w,r):
                    v=np.maximum(0.,1-(yy/ri)**2)**m/(ri*beta(.5,m+1))
                    lengths.append(np.sum((v@(wi/wi.sum()))>=cutoff)*step)
            gridlengths.append(np.mean(lengths))
        assert abs(gridlengths[1]-gridlengths[0])<.0005
        print('%-15s threshold %.6f coverage %.5f lengths %.7f %.7f'%(
              name,cutoff,accept.mean(),*gridlengths))
    center=train[:,-1].mean()
    radius=np.sort(abs(cal[:,-1]-center))[len(cal)-k]
    print('Mean-centered interval coverage %.5f length %.7f'%(
        (np.abs(test[:,-1]-center)<=radius).mean(),2*radius))

if __name__=='__main__': run()
