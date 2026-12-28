"""Two-mode population, local meter, neighboring target. Fixed pulse schedule.
The source contact is diagonal in population. In a number sector the simulation
of that factor is exact, so no Fock-space truncation is needed.
"""
import math
import numpy as np
from numpy.polynomial.polynomial import polymul
import local_echo as core

def harmonics(K):
    if K<1 or K%2!=1: raise ValueError('Use a positive odd cutoff')
    q=np.zeros(K+1)
    for j in range((K+1)//2):
        q[2*j+1]=math.comb(2*j,j)/(2*4**j*(2*j+1))
    coeff=np.zeros_like(q)
    power=q.copy()
    for j in range(1,K+1,2):
        coeff+=power/j
        power=polymul(power,polymul(q,q))[:K+1]
    return [(k,(-1)**((k-1)//2)*sum(
            coeff[m]*math.comb(m,(m-k)//2)*2**(1-m) for m in range(k,K+1,2)))
            for k in range(1,K+1,2)]

def reference(t,phi):
    N=np.cos(phi)*core.Z+np.sin(phi)*core.X
    B=-.5*(core.I-t*N)
    G=-B/np.sqrt(np.linalg.det(B))
    return t,N,G

def contact_spectrum():
    t=np.linspace(-.25,.25,4001)
    print('K, maximum error, analytic endpoint error (positive-coefficient Taylor tail)')
    for K in (1,3,5,7,9,11,13):
        S=sum(c*np.sin(2*k*t) for k,c in harmonics(K))
        err=max(abs(S-np.arctanh(t)))
        end=np.arctanh(.25)-sum(c*np.sin(.5*k) for k,c in harmonics(K))
        assert abs(err-end)<1.e-13
        print('%2d  %.9g  %.9g'%(K,err,end))

def run():
    contact_spectrum()
    print('N n1 phi K m grid | contact intervals, kicks, split error, spin leakage, joint fidelity, metric error, norm^2')
    # Switch the common simulator to the contact signal and the contact schedule.
    old=core.harmonics,core.reference
    try:
        core.harmonics=harmonics
        core.reference=reference
        for n1,ph,K,m,n in [(147,.81,7,8,129),(147,.81,11,2,65),(147,.81,11,4,65),
              (147,.81,11,8,65),(147,.81,11,16,65),(147,.81,11,8,129),
              (50,1.19,11,8,129),(134,2.30,11,8,129),(100,0,11,8,129)]:
            t=(2*n1-200)/400
            vals=core.check_run(t,ph,K,m,n)
            print('200 %d %.2f %d %d %d | %d %d %.7g %.7g %.9f %.7g %.12f'%(n1,ph,K,m,n,*vals),flush=True)
            if m==8: assert vals[-3]>.998 and vals[-2]<.02
    finally:
        core.harmonics,core.reference=old
if __name__=='__main__': run()
