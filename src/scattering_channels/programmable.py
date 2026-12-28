"""Algebra checks for the programmable family. These angles need not be learned."""
import numpy as np
from math import sin,cos,pi
from scipy.linalg import expm
from channels import coeff
def run():
    I=np.eye(2);X=np.array([[0.,1],[1,0]]);Y=np.array([[0,-1j],[1j,0]]);Z=np.diag([1.,-1])
    def mat(d,axes):
        a=np.array([[1.]])
        for j in reversed(range(d)):a=np.kron(a,axes.get(j,I))
        return a
    def rotation(x,t):return expm(-1j*t*x)
    errors=[]
    for d in (3,4,5,6):
        n=1<<(d-1);P=np.zeros((2*n,n))
        for v in range(n):P[v+n*(v.bit_count()%2),v]=1.
        for i in range(d-1):
            A=mat(d-1,{i:Y})
            errors.append(np.max(abs(mat(d,{i:Y,d-1:X})@P-P@A)))
            for j in range(i+1,d-1):
                errors.append(np.max(abs(mat(d,{i:Y,j:X})@P-P@mat(d-1,{i:Y,j:X}))))
        u=mat(d,{0:Y,1:X});v=mat(d,{1:Y,2:X})
        assert abs(np.linalg.norm(u@v-v@u,2)-2)<1.e-12
    # Represent a two-qubit complex state by data bits 1 and 2 and a phase bit at 0.
    def lift(A):return np.kron(A.real,I)+np.kron(A.imag,-1j*Y)
    def ry(i,t):return rotation(mat(3,{i:Y}),t)
    def yx(i,j,t):return rotation(mat(3,{i:Y,j:X}),t)
    def yz(i,j,t):return ry(j,-pi/4)@yx(i,j,t)@ry(j,pi/4)
    def rz(i,t):return yz(0,i,-t)
    def rx(i,t):return yx(0,i,-t)
    for i in (1,2):
        for t in (.15,pi/4,-.3):
            for axis,gate in ((X,rx),(Y,ry),(Z,rz)):
                errors.append(np.max(abs(gate(i,t)-lift(rotation(mat(2,{i-1:axis}),t)))))
    cy=ry(1,pi/4)@yz(1,2,-pi/4)
    # exp(+i pi/4) Rz(pi/2) on control gives S=diag(1,i).
    phase=ry(0,pi/4)@rz(2,pi/4)
    target=np.eye(4);target[2:,2:]=X
    cx=rz(1,-pi/4)@phase@cy@rz(1,pi/4)
    errors.append(np.max(abs(cx-lift(target))))
    assert max(errors)<1.e-11,errors
    print('Programmable parity encoding, commutators and logical gates passed.',len(errors),'errors, max',max(errors))
if __name__=='__main__':run()
