"""Three-qubit implementation and the unconditional law of the binary root pump."""
from functools import lru_cache
from math import asin,sqrt,comb
import numpy as np
import gates

@lru_cache(maxsize=32)
def library(m,alpha):
    if not isinstance(m,(int,np.integer)) or m<1 or m>256 or not np.isfinite(alpha) or alpha<0:
        raise ValueError('Use an integer batch length 1..256 and nonnegative smoothing.')
    k=np.arange(m+1);s=np.sqrt((k+alpha)/(m+2*alpha))
    return k,np.array([comb(m,int(x)) for x in k],float),s

def rates(p,m=16,alpha=.25):
    p=np.asarray(p,float)
    if not ((p>=0)&(p<=1)).all(): raise ValueError('Invalid drive.')
    k,c,s=library(m,alpha)
    prob=(p[...,None]**k)*((1.-p[...,None])**(m-k))*c
    return (prob@s)**2,(prob@s[::-1])**2

def response(p,m=16,alpha=.25,steps=4):
    up,down=rates(p,m,alpha);h=up+down;q=up/h
    if steps is None:return q
    if steps<0 or not isinstance(steps,(int,np.integer)):raise ValueError('Invalid number of cycles.')
    return q+(.5-q)*np.clip(1-h,0,1)**steps

def schedule(tape,m=16,alpha=.25):
    # Conditional law of any one fixed sequence of batch counts.
    z=np.asarray(tape);s=library(m,alpha)[2]
    q=np.full(z.shape[:-2],.5)
    for t in range(z.shape[-2]):
        i,j=z[...,t,0],z[...,t,1]
        up=s[i]*s[j];down=s[m-i]*s[m-j]
        q=up+(1-up-down)*q
    return q

def resample(z,w,rng,shots,m=16,steps=4):
    """Use individual observations with replacement. No success frequency needed."""
    z=np.asarray(z,dtype=np.int8)
    if z.ndim!=1 or not np.logical_or(z==0,z==1).all() or w<1:raise ValueError('Invalid input.')
    n=len(z)
    # Two copies of each observation and w pseudo-bits of each kind.
    bank=np.concatenate([z,z,np.zeros(w,dtype=np.int8),np.ones(w,dtype=np.int8)])
    idx=rng.integers(len(bank),size=(shots,steps,2,m))
    return bank[idx].sum(-1)

def export(tape,m=16,alpha=.25):
    s=library(m,alpha)[2];tape=np.asarray(tape)
    if tape.ndim!=2 or tape.shape[-1]!=2 or tape.dtype.kind not in 'iu' or np.max(tape)>m or np.min(tape)<0:
        raise ValueError('Each cycle needs two integer counts.')
    text=['OPENQASM 2.0;','include "qelib1.inc";','qreg q[3];','creg c[1];',
          'h q[0];','cx q[0],q[1];','reset q[1];']
    for pair in tape:
        for wire,obs in enumerate(pair,1):
            k=int(obs)
            half0=asin(sqrt(s[k]));half1=asin(sqrt(s[m-k]))
            text.extend([f'ry({half0+half1:.17e}) q[{wire}];',f'cx q[0],q[{wire}];',
                         f'ry({half0-half1:.17e}) q[{wire}];',f'cx q[0],q[{wire}];'])
        text.extend(['ccx q[1],q[2],q[0];','reset q[1];','reset q[2];'])
    return '\n'.join(text+['measure q[0] -> c[0];'])+'\n'

def simulate(text,probe=None):
    rho=gates._evolve(text,probe)
    return float(np.clip(rho.diagonal()[1::2].real.sum(),0,1))
