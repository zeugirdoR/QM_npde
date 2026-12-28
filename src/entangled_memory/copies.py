"""Average same-stream copies, to test distinguishability with joint readout.
Two-site example from strong/strong.py. No assumption of independent input draws
between copies. Density matrices only, small fixed widths and copy numbers.
"""
import numpy as np
from strong.strong import dense_parts,single,kron

def pair():
    theta,D,A=dense_parts(2)
    return [D[:,None]*kron([single(t,b) for t in theta]) for b in (0,1)]
def channel(u,p,x):
    return sum(a*(v@x@v.conj().T) for a,v in zip([1-p,p],u))
def run():
    for r in (1,2,3):
        u=[kron([v]*r) for v in pair()]
        N=4**r
        s=np.ones((N,N),complex)/N;t=s.copy()
        print('copies',r)
        for k in range(1,1025):
            s=channel(u,.2,s);t=channel(u,.8,t)
            if k in (1,4,16,64,256,1024):
                d=.5*np.sum(abs(np.linalg.eigvalsh(s-t)))
                assert abs(np.trace(s)-1)<1e-10 and abs(np.trace(t)-1)<1e-10
                print(k,'trace distance',float(d),'lower bound on average H',float((1-d)*np.sqrt(.2)/2))
        assert d<1e-8
if __name__=='__main__':run()
