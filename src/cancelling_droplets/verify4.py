"""Independent polynomial, dense-gate, branch and orientation checks."""
from pathlib import Path
from math import factorial
from collections import Counter
import json,sys
import numpy as np
from scipy.linalg import hadamard
import eighth
import fourth as m, truth, rewrite as r, device, rewrite_gate, fast_gate, study as sc
from timing import wiredepth
from experiment import H
def dense_projector(g,step):
    frame,mask,i,axis,t=step
    if frame=='W':U=hadamard(g.M)/np.sqrt(g.M)
    else:
        A=np.exp(-2j*np.pi*np.outer(np.arange(g.B),np.arange(g.B))/g.B)/np.sqrt(g.B)
        U=np.ones((1,1))
        for j in range(g.d):U=np.kron(A,U)
        if frame=='S':U=U[:,r.shear(g,i)]
    z=U.conj().T@(mask[:,None]*U)
    assert np.max(abs(z.imag))<1e-12
    return z.real
def series(f,kind,N=8):
    # Direct polynomial multiplication of the ENTIRE D*2^d unitary, coefficient by coefficient.
    D=f.g.M;R=1<<f.g.d;M=D*R
    U=np.zeros((N+1,M,M));U[0]=np.eye(M)
    X=np.array([[0.,1.],[1.,0.]]);Y=np.array([[0.,-1.],[1.,0.]]);Z=np.diag([1.,-1.])
    for spec in f.spec(1.,kind):
        name,mask,i,axis,a=spec;j=(i+1)%f.g.d
        G=np.ones((1,1))
        for k in reversed(range(f.g.d)):
            op=Y if i==k else (X if axis=='X' else Z) if j==k else np.eye(2)
            G=np.kron(G,op)
        P=dense_projector(f.g,spec)
        powers=[np.kron(v,P) for v in (np.eye(R),G,-np.eye(R),-G)]
        V=U.copy()
        for n in range(1,N+1):V[n:]+=a**n/factorial(n)*(powers[n%4]@U[:-n])
        U=V
    state=(U[:,:,:D]@f.s).reshape(N+1,R,D)
    law=np.array([sum(np.sum(state[j]*state[k-j],axis=0) for j in range(k+1)) for k in range(N+1)])
    expect=8*f.s*f.tangent if kind=='strict' else m.short4(f)
    assert np.max(abs(law[1:4]))<1e-11 and max(abs(law[4]-expect))<1e-11
    if kind=='strict':
        assert np.max(abs(U[1:4]))<1e-11 and max(abs(law[5]))<1e-11
        c=np.zeros((D,D))
        for p,q,s in f.pairs:
            A=dense_projector(f.g,p);B=dense_projector(f.g,q)
            c+=4*s*(A@B-B@A)
        assert np.max(abs(U[4]-np.kron(np.eye(R),c)))<1e-11
    print(kind,'operator max coefficients 1:5',np.max(abs(U[1:6]),axis=(1,2)),'density 1:6',np.max(abs(law[1:7]),axis=1),'quartic error',max(abs(law[4]-expect)))
    return law
def execute(text,m0,d,flag):
    # Every CNOT to a fresh unused record is exactly computational dephasing on its control.
    lines=text.splitlines();n=m0+d+int(flag);D=1<<n;idx=np.arange(D);rho=np.zeros((D,D),complex);rho[0,0]=1
    mnext=n
    assert lines[-m0:]==[f'measure q[{i}] -> c[{i}];' for i in range(m0)]
    def left(U,name,mask,t,a):
        if name=='cx':
            ids=idx[(idx&mask)==mask];U[ids]=U[ids^t];return
        if name=='cu1':
            ids=idx[(idx&(mask|t))==(mask|t)];U[ids]*=np.exp(1j*a);return
        assert name in ('ry','h')
        if name=='ry':c=np.cos(a/2);s=np.sin(a/2);b=-s;e=c
        else:c=s=b=1/np.sqrt(2);e=-c
        ids=idx[(idx&t)==0]
        x=U[ids];y=U[ids|t]
        U[ids]=c*x+b*y;U[ids|t]=s*x+e*y
    for op in lines[4:-m0]:
        name,mask,t,a=device.parse(op)
        if t>=D:
            assert name=='cx' and t==(1<<mnext) and mask<D
            mnext+=1;rho[((idx[:,None]^idx[None,:])&mask)!=0]=0.
        else:
            assert mask<D
            left(rho,name,mask,t,a);left(rho.T,name,mask,t,-a if name=='cu1' else a)
    assert lines[2]==f'qreg q[{mnext}];'
    p=rho.diagonal().real
    if flag:assert abs(sum(p[D//2:]))<1e-11
    return p.reshape(-1,1<<m0).sum(0)
def example(save):
    g=m.Grid(2,2);f=m.learn(truth.data('curve',g,96,439901),2)
    Y=m.reflection_table(f);tc=sc.read('choice4.json')
    z=tc['dephased'];alpha=float(np.arccos((1-2*z)**.25));beta=float(np.arcsin(z**.25))
    L=series(f,'strict');series(f,'short')
    from dataclasses import replace
    opposite=replace(f,pairs=[(a,b,-sig) for a,b,sig in f.pairs],tangent=-f.tangent)
    E=.5*(L+series(opposite,'strict'))
    err8=np.max(abs(E[8]-eighth.response(f)))
    print('twirl: max abs through degree seven, max degree eight, formula error',np.max(abs(E[1:8])),np.max(abs(E[8])),err8)
    assert np.max(abs(E[1:8]))<1e-10 and err8<1.e-10
    result={'family':'curve','seed':439901,'n':96,'bits':2,'d':2,'initial':(f.s*f.s).tolist(),
            'masks':[(p[2],np.flatnonzero(p[1]).tolist(),np.flatnonzero(q[1]).tolist(),s) for p,q,s in f.pairs],'circuits':{}}
    def check(name,t,o,rec,kind='strict'):
        strict=kind=='strict'
        if strict:text,ops=fast_gate.compile_circuit(f,t,o,rec)
        else:text,ops=rewrite_gate.compile_circuit(g,f.s*f.s,f.spec(t,'short',o),rec=='all')
        if rec=='none':q=f.law(t,kind,o)
        elif rec=='block':q=m.deph_law(Y,np.sin(t)**4)
        else:q=f.dephased(t,kind)
        path=Path(name+'.qasm')
        if save:path.write_text(text)
        assert path.read_text()==text
        prob=execute(text,g.m,g.d,strict)
        err=float(np.max(abs(prob-q)));assert err<1e-10
        if rec=='none':
            ref=r.law(g,f.s,f.spec(t,kind,o))
            assert np.max(abs(ref-q))<1e-11
        stats=dict(Counter(op[0] for op in ops))
        result['circuits'][name]=dict(angle=t,orientation=o,record=rec,kind=kind,expected=q.tolist(),error=err,gates=stats,depth=wiredepth(ops),register=text.splitlines()[2])
        print(name,stats,err)
        return q
    for name,rec,t in [('nested','none',tc['strict']),('every','all',tc['strict']),('blocks','block',tc['strict']),
                       ('every_tuned','all',alpha),('blocks_tuned','block',beta)]:
        check(name,t,1,rec)
    check('short',tc['short'],1,'none','short')
    check('short_every',tc['short'],1,'all','short')
    check('short_tuned',float(2*np.arcsin(np.sqrt(z))),1,'all','short')
    for rec in ('none','block','all'):
        for tag,o in [('forward',1),('reversed',-1)]:check('witness_'+tag+'_'+rec,1.10,o,rec)
    programs=result['circuits'];Q=lambda name:np.array(programs[name]['expected'])
    ids=np.flatnonzero(Q('witness_forward_none')>Q('witness_reversed_none')+1e-12)
    result['event']=ids.tolist()
    vals={k:float(sum(Q(k)[ids])) for k in programs if k.startswith('witness')}
    print('event',ids,vals)
    result['rates']=vals
    for t in (.025,.05,.10,.20,.40,.525,1.1):
        y=f.law(t);v=f.law(t,orient=-1);sig=.5*sum(abs(y-v))
        print('angle',t,'orientation TV',sig,'TV/t^4',sig/t**4)
    if save:Path('examples4.json').write_text(json.dumps(result,indent=1))
    else:assert result['event']==sc.read('examples4.json')['event']
if __name__=='__main__':example('--save' in sys.argv)
