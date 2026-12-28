"""Small single-lookup interference test. A loss is a failed scheduled trial."""
import numpy as np
from router import lookup,H
from functools import reduce
from experiment import WORDS
def probabilities(words,mark,offset=0.):
    U=lookup(words,4,offset)
    F=np.kron(H,H)
    u=F[:,0]
    plus,minus=H[:,0],H[:,1]
    w=reduce(np.kron,[minus if mark&(8>>j) else plus for j in range(4)])
    psi=U@np.kron(u,w)
    address=F@psi.reshape(4,16)
    probs=np.sum(abs(address)**2,axis=1)
    assert abs(probs.sum()-1.)<1.e-13
    return probs
if __name__=='__main__':
    for words in [WORDS,[WORDS[i] for i in [0,2,1,3]]]:
        print('file',words)
        for mask in [8,4,12]:
            probs=probabilities(words,mask)
            print('mask %04d'%int(format(mask,'04b')),'p(00,01,10,11)',probs.round(7))
            assert max(probs)>.999999999
    print('Phase error control, original file and mask 1000')
    for delta in [0.,.05,.2,.8,np.pi]:
        p=probabilities(WORDS,8,delta)
        print('offset',delta,'P(10)',p[2])
        assert abs(p[2]-np.cos(delta/2)**2)<1.e-13
    print('Dephasing prior to address Hadamards gives',np.diag(np.kron(H,H)@(np.eye(4)/4)@np.kron(H,H)))
