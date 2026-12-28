"""End-to-end unconditional grid learner. Backend returns one integer per shot."""
import numpy as np
import router_gates as gates
from roots import Grid
import routed

def histogram(g,words,shots):
    z=np.asarray(words)
    if z.ndim!=1 or z.size!=shots or shots<=0:raise ValueError('Return one joint word per shot')
    x=gates.decode(g,z)
    return np.bincount(x,minlength=g.M)/shots

def fit(g,X,run,mode='AB',shots=None):
    s=np.sqrt(routed.pilot(g.counts(X)))
    code=gates.compile(g,s,mode,True)
    if shots is None:shots=16*g.M
    return histogram(g,run(code,shots),shots)

def query(g,p,Q):
    return g.M*p[g.labels(Q)]

def demo(save=False):
    from pathlib import Path
    import device,truth
    rng=np.random.default_rng(86375);g=Grid(2,2)
    X=truth.data('curve',g,2048,39741)
    n=g.counts(X);s=np.sqrt(routed.pilot(n))
    print('4x4 counts',n.tolist())
    for mode in ['AB','wide']:
        fname=Path('joint_'+mode+'.qasm')
        def run(code,shots):
            if save:fname.write_text(code)
            assert code==fname.read_text()
            prob,state=device.simulate(code)
            assert max(state)<g.M**2
            T=gates.dense(g,s,mode)
            assert max(abs(prob-abs(T.T.ravel())**2))<1.e-11
            vals=np.linalg.svd(T,compute_uv=False)
            print(mode,gates.gatecounts(code),'Schmidt rank',sum(vals>1.e-11),'purity',np.sum(vals**4))
            return rng.choice(len(prob),size=shots,p=prob/prob.sum())
        p=fit(g,X,run,mode,32768)
        assert p.sum()==1 and p.min()>=0
        print(mode,'all-shot decoded 4x4 cell masses',p.reshape(4,4),flush=True)
    for bogus in [np.array([0,1,2]),np.array([-3,2]),np.array([0,g.M**2])]:
        try:histogram(g,bogus,2)
        except ValueError:pass
        else:raise AssertionError('invalid result')
if __name__=='__main__':
    import sys
    demo('--save' in sys.argv)
