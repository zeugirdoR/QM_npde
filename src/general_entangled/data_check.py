"""Optional checks on two data tables bundled with scikit-learn 1.5.2.
Measures arithmetic and readout error versus a fitted KDE, not true PDF error.
"""
from sklearn.datasets import load_iris,load_wine
import numpy as np
from droplet import Droplet
def check(name,load):
    data=load().data
    rng=np.random.default_rng(5021)
    ids=rng.permutation(len(data))
    X,Y=np.split(data[ids],[int(.8*len(ids))])
    n,d=X.shape
    cov=np.cov(X,rowvar=False)
    S=(d+6)*n**(-2/(d+4))*(.9*cov+.1*np.diag(np.diag(cov)))
    model=Droplet(X,S)
    scores=np.array([model.scores(x) for x in Y])
    rounded=np.array([model.scores(x,bits=12) for x in Y])
    a=scores.mean(axis=1)
    ids=np.arange(len(Y))
    sq=[]
    for M in [100,1000,10000]:
        v=np.mean(scores.var(axis=1)/M)
        vb=np.mean(a*(1-a)/M)
        # Every scheduled read is retained. The digital bias is tabulated separately.
        sq.append((M,v**.5,vb**.5))
        assert vb>=v-1.e-15
    print(name,'d',d,'n',n,'queries',len(Y),'unsupported',np.sum(a==0))
    print('mean normalized score',a.mean(),'max digital mean error',abs(rounded.mean(axis=1)-a).max())
    print('mean binary variance / mean direct variance',vb/v)
    for M,dr,bi in sq:
        print('%5d direct RMS %.8g binary RMS %.8g'%(M,dr,bi))
if __name__=='__main__':
    for item in [('Iris',load_iris),('Wine',load_wine)]: check(*item)
