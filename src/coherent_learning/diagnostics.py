"""Numerically test the signed six-way moment and threshold precision on all 64 replicates.
Probe the finite-grid bias of gating root amplitudes with probability moments."""
import numpy as np
from scipy.fft import fftn
import truth,bench,report,coherent
from roots import Grid

def H(a,b):return np.linalg.norm(np.sqrt(a)-np.sqrt(b))/np.sqrt(2.)
def main():
    Z=[r for r in report.read() if r['law']=='joint'];g=Grid(6,2);coord=(1,3,3,3,3,3)
    true=-.425*np.sinc(.25)**6
    print('signed binned truth',true)
    print('H floor',np.sqrt(1.-np.linalg.norm(truth.continuous_weights('joint',g).mean(0))))
    for n in truth.SIZES:
        v=[]
        for r in Z:
            if r['N']!=n:continue
            x=truth.data('joint',g,n,r['seed'])
            y=[]
            for key in ('raw','pairwise','coherent','shots','grid'):
                q=bench.fit(key,g,x,r['seed'])[0].q
                m=fftn(q.reshape((g.B,)*g.d))[coord]
                y.append(m)
            v.append(y)
        v=np.array(v)
        print(n,'raw pairs full shots grid')
        print('mean signed',v.real.mean(0),'mean modulus',abs(v).mean(0),'mean absolute error',abs(v-true).mean(0))
        print('retained',sum(abs(v[:,0])**2>=np.log(g.M)/n))
    print('four-cell check with arbitrarily many exact replications')
    g=Grid(1,2)
    for t in (100,10000,1000000):
        n=np.array([9,5,1,5])*t
        q,a=coherent.simulate(g,n,detail=True)
        print(n.sum(),q,a['keep'],H(n/n.sum(),q))
if __name__=='__main__':main()
