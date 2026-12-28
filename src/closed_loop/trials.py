"""Shared sign-family and ordinary input generators."""
import truth, numpy as np
STRESS=[('sign'+str(2*k),2*k,1) for k in (2,4,6)]
CASES=truth.CASES+STRESS
RATES=(16,256,4096,65536)

def chars(k,h=None):
    if h is None:h=k//2
    r=1<<k
    z=np.arange(r);pop=np.array([int(i).bit_count()&1 for i in z])
    parity=pop[z% (1<<h)]
    w=z>>h
    return 1.-2.*(parity[:,None]^parity[None,:]^pop[w[:,None]&w[None,:]])
def signlaw(k,sgn=1,eta=.8,h=None):
    return (1+sgn*eta*chars(k,h).T.ravel())/(1<<(2*k))
def sample(name,g,n,seed):
    if not name.startswith('sign'):
        return truth.data(name,g,n,seed),np.load('weights_'+name+'.npy')
    p=signlaw(g.d//2,1 if seed%2==0 else -1)
    rng=np.random.default_rng(seed)
    z=rng.choice(g.M,n,p=p)
    X=(((z[:,None]>>np.arange(g.d))&1)+rng.random((n,g.d)))*.5
    return X,np.tile(np.sqrt(p),(8,1))

