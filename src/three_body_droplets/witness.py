"""Three physical qubits, no work bits. A local-Z signal with a zero two-body slope."""
from itertools import product
from pathlib import Path
import numpy as np
from scipy.linalg import expm
from base import inverse
from chip import export
import tri_check as check,triad as tr,device,compare
from roots import Grid
g=Grid(1,1);s=np.array([np.cos(np.pi/8),np.sin(np.pi/8)]);b=np.array([0.,1.])
x=check.tensor([s]*3);I=np.eye(2);X=I[::-1];Z=np.diag([1.,-1.]);Y=1j*X@Z
paulis=dict(I=I,X=X,Y=Y,Z=Z)
f=np.array([1.,-1.])-1/np.sqrt(2.);F=check.tensor([f]*3)
def matrices():
    P=np.outer(s,s);Q=P-I/2
    w=check.score_root(s,b);L=np.outer(w,s)-np.outer(s,w)
    K3=np.zeros((8,8));K2=K3.copy()
    for ops,weight in check.frames(g):
        for a in range(3):
            j,k=[r for r in range(3) if r!=a]
            A=[op@Q@op.T for op in ops]
            A[a]=ops[a]@L@ops[a].T
            m,n=s@A[j]@s,s@A[k]@s
            K3+=weight*check.tensor(A)
            B=[mat.copy() for mat in A];B[j]-=m*I;B[k]-=n*I
            K2+=weight*(check.tensor(A)-check.tensor(B))
    assert np.max(abs(K3-sum(check.matrices(g,s,b)[2])))<1.e-14
    z=(K3-K2)@x
    for M in check.cut(z,2):assert max(abs(s@M))<1.e-13
    return K3,K2
def decompose(K):
    out=[];H=1j*K
    for name in map(''.join,product('IXYZ',repeat=3)):
        P=check.tensor([paulis[c] for c in name])
        weight=np.vdot(P,H).real/8
        if abs(weight)>1.e-12:out.append((name,weight,P))
    assert abs(sum(w*P for n,w,P in out)-H).max()<1.e-13
    return out
def program(terms,t):
    ops=[('ry',np.pi/4,j) for j in range(3)]
    seq=[(p,w/2,M) for p,w,M in terms[:-1]]
    seq=seq+[terms[-1]]+seq[::-1]
    ref=x.astype(complex)
    for name,w,M in seq:
        basis=[];q=[]
        for j,c in enumerate(name):
            if c=='I':continue
            if c=='Y':basis.append(('u1',-np.pi/2,j))
            if c in 'XY':basis.append(('h',j))
            q.append(j)
        parity=[('cx',j,q[-1]) for j in q[:-1]]
        ops+=basis+parity+[('u1',2*w*t,q[-1])]+inverse(parity)+inverse(basis)
        ref=np.cos(w*t)*ref-1j*np.sin(w*t)*(M@ref)
    code=export(ops,3)
    p,state=device.simulate(code);p=p.reshape(2,2,2).T.ravel()
    assert np.max(abs(p-abs(ref)**2))<1.e-12
    return code,p,len(ops),sum(op[0]=='cx' for op in ops)
def main():
    K3,K2=matrices()
    direct=2*F@(x*(K3@x));start=F@(x*x)
    assert abs(start)<1.e-14 and abs(2*F@(x*(K2@x)))<1.e-13
    print('Initial centered observable',start,'zero-time slopes (three and matched two)',direct,2*F@(x*(K2@x)))
    c=check.score_root(s,b)[1]*s[0]
    print('L scale',c,'exact c/(4 sqrt2)',c/(4*np.sqrt(2)))
    assert abs(direct-c/(4*np.sqrt(2)))<1e-12
    slopes={}
    for tag,K in [('three',K3),('two',K2)]:
        parts=decompose(K)
        print(tag,'Pauli expansion of iK',[(n,round(w,9)) for n,w,M in parts])
        if tag=='three':
            assert len(parts)==9 and all(abs(w-c/6)<1.e-12 and 'I' not in n for n,w,M in parts)
        else:assert all('I' in n for n,w,M in parts)
        for den in [4,8,16,128]:
            t=1/den;vals=[];variances=[];approx=[]
            for sign in [1,-1]:
                code,p,ng,ncx=program(parts,sign*t)
                if den<=16:Path('signal_'+tag+'_'+('plus' if sign>0 else 'minus')+'_'+str(den)+'.qasm').write_text(code)
                vals.append(F@p);variances.append((F*F)@p-vals[-1]**2)
                exact=(expm(sign*t*K)@x)**2;approx.append(abs(p-exact).sum()/2)
            deriv=(vals[0]-vals[1])/(2*t);se=np.sqrt(sum(variances)/10000)/(2*t)
            print(tag,'t',t,'gates/CX',ng,ncx,'means',np.round(vals,9),'slope',deriv,'SE at 10k each sign',se,'max TV vs exp',max(approx))
            slopes[tag,den]=(deriv,se)
    print('Ideal 10k shots per circuit. Contrast and standard error for independently run programs')
    for den in [4,8,16]:
        a,sa=slopes['three',den];b0,sb=slopes['two',den]
        print('t',1/den,'slope gap',a-b0,'SE',np.hypot(sa,sb))
    assert abs(slopes['three',128][0]-direct)<1.e-4 and abs(slopes['two',128][0])<1.e-4
if __name__=='__main__':main()
