"""Fit a grid from ordinary rows using an all-shot OpenQASM backend."""
import numpy as np
import echo_gates as gates
from roots import Grid
from routed import pilot

def histogram(g,words,shots):
    z=np.asarray(words)
    if z.ndim!=1 or z.size!=shots or shots<=0:raise ValueError('Return one joint word per shot')
    x=gates.decode(g,z)
    return np.bincount(x,minlength=g.M)/shots

def fit(g,X,run,mode='AB',shots=None,reflect=True,literal=False):
    s=np.sqrt(pilot(g.counts(X)))
    code=gates.compile(g,s,mode,literal=literal,reflect=reflect)
    if shots is None:shots=16*g.M
    return histogram(g,run(code,shots),shots)

def query(g,p,Q):
    return g.M*p[g.labels(Q)]

def demo(save=False):
    from pathlib import Path
    import device,truth,protected
    rng=np.random.default_rng(86375);g=Grid(2,2)
    X=truth.data('curve',g,2048,39741)
    n=g.counts(X);s=np.sqrt(pilot(n))
    print('4x4 counts',n.tolist())
    for mode in ['AB','wide']:
        for literal,reflect in [(True,True),(False,True),(False,False)]:
            label='literal' if literal else ('compiled' if reflect else 'unreflected')
            fname=Path('density_'+mode+'_'+label+'.qasm')
            def run(code,shots):
                if save:fname.write_text(code)
                assert code==fname.read_text()
                prob,state=device.simulate(code);assert max(state)<g.M**2
                T=protected.pos(g,s,mode,reflect=reflect)
                assert max(abs(prob-abs(T.T.ravel())**2))<1.e-11
                vals=np.linalg.svd(T,compute_uv=False)
                print(mode,label,gates.gatecounts(code),'Schmidt rank',sum(vals>1.e-11),'purity',np.sum(vals**4))
                return rng.choice(len(prob),size=shots,p=prob/prob.sum())
            p=fit(g,X,run,mode,32768,reflect,literal)
            assert p.sum()==1 and p.min()>=0
            print('decoded mass',p.reshape(4,4))
    for bogus in [np.array([0,1,2]),np.array([-3,2]),np.array([0,g.M**2])]:
        try:histogram(g,bogus,2)
        except ValueError:pass
        else:raise AssertionError('invalid result')
if __name__=='__main__':
    import sys
    demo('--save' in sys.argv)
