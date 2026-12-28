"""Two-qubit binary collision, and independent serialized density-matrix simulation."""
import numpy as np
from math import asin,sqrt,cos,sin
import re

def export(z,w=1):
    if w<=0 or any(b not in (0,1) for b in z):raise ValueError()
    q=['OPENQASM 2.0;','include "qelib1.inc";','qreg q[2];','creg c[1];','h q[0];']
    for t,b in enumerate(z,1):
        if t>1:q.append('reset q[1];')
        if b:q.append('x q[1];')
        a=asin(1/sqrt(t+w))
        q.extend(['cx q[0],q[1];',f'ry({a:.18f}) q[0];','cx q[1],q[0];',
                  f'ry({-a:.18f}) q[0];','cx q[1],q[0];','cx q[0],q[1];'])
    return '\n'.join(q+['measure q[0] -> c[0];'])+'\n'

def simulate(text):
    # Basis |D,M>, little-endian M. Kraus sum implements unconditional reset.
    I=np.eye(2);h=np.array([[1.,1.],[1.,-1.]])/sqrt(2);x=I[::-1]
    U={'h q[0];':np.kron(I,h),'x q[1];':np.kron(x,I),
       'cx q[0],q[1];':np.eye(4)[[0,3,2,1]],'cx q[1],q[0];':np.eye(4)[[0,1,3,2]]}
    rho=np.zeros((4,4));rho[0,0]=1.
    q=text.splitlines()
    assert q[2:4]==['qreg q[2];','creg c[1];'] and q[-1]=='measure q[0] -> c[0];'
    for line in q[4:-1]:
        if line=='reset q[1];':
            s=rho[:2,:2]+rho[2:,2:];rho.fill(0);rho[:2,:2]=s;continue
        if line.startswith('ry('):
            theta=float(line.split('(')[1].split(')')[0])/2
            c,s=cos(theta),sin(theta);u=np.kron(I,np.array([[c,-s],[s,c]]))
        else:u=U[line]
        rho=u@rho@u.T
    assert abs(np.trace(rho)-1)<1e-9
    return float(np.clip(rho[1,1]+rho[3,3],0.,1.))
