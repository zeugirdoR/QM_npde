"""Synthetic validation. Run from repking with python -m extra.validate."""
import time
import numpy as np
import classic
from extra.method import median, _posterior


def draw(seed=832683):
    rng=np.random.default_rng(seed)
    def draw_one(center,width):
        while True:
            u=rng.uniform(-1.,1.)
            if rng.random()<np.cos(.5*np.pi*u)**2:return center+width*u
    bits=(np.arange(8)[:,None]>>np.arange(3))&1
    truth=[]
    for j in [0,1,2]:
        for _ in range(16):
            alpha=np.array([draw_one(c,.20) for c in (1.50,1.57,1.50)])
            a=np.tile(.5*alpha,(8,1))
            if j:
                theta=rng.choice([-1,1])*draw_one(.22,.08)
                a[:,j-1]+=theta*(1-2*bits[:,j])
            amp=np.where(bits,np.sin(a),np.cos(a)).prod(1)
            truth.append(amp)
    truth=np.array(truth)[rng.permutation(len(truth))]
    x=np.stack([rng.multinomial(30000,u*u) for u in truth])
    return x,truth


def main():
    x,truth=draw()
    prev=None
    all_u={}
    for power,seed in [(12,117283),(14,774366),(16,183388)]:
        start=time.perf_counter()
        v,r=median(x,power=power,seed=seed,diagnostics=True)
        print('nodes',2**power,'seed',seed,'seconds for 48',time.perf_counter()-start,'max iterations',r[:,0].max(),'max final step',r[:,1].max(),'min ESS fraction',r[:,2].min(),'posterior mean H reduction vs H² action',np.mean(r[:,3]-r[:,4]))
        assert v.shape==truth.shape and v.min()>0 and np.max(np.abs((v*v).sum(1)-1))<1.e-12
        if prev is not None:
            delta=np.linalg.norm(v-prev,axis=1)/np.sqrt(2.)
            print('  successive median H, mean/max',delta.mean(),delta.max())
        all_u[power]=v;prev=v
    bayes=classic.bayes(x)
    print('max absolute amplitude difference from classic.bayes initialization',np.max(abs(_posterior(x,112)[2]-bayes)))
    for label,z in [('Bayes H²',bayes)]+list(all_u.items()):
        h=np.linalg.norm(z-truth,axis=1)/np.sqrt(2.)
        print('method',label,'mean H',h.mean(),'mean H²',np.mean(h*h))
    delta=np.linalg.norm(all_u[12]-all_u[16],axis=1)/np.sqrt(2.)
    print('4096 vs 65536 H mean/max',delta.mean(),delta.max())
    print('Bayes H² vs 65536 H mean/max',np.mean(np.linalg.norm(bayes-all_u[16],axis=1))/np.sqrt(2.),np.max(np.linalg.norm(bayes-all_u[16],axis=1))/np.sqrt(2.))


if __name__=='__main__':main()
