from pathlib import Path
from collections import Counter
import numpy as np, json, re
import gates,device,coherent,learner
from roots import Grid
from math import pi,sqrt,log

def full(rows,erase):
    N,d=rows.shape;g=Grid(d,2);X=np.arange(g.M)
    digits=(X[:,None]>>(2*np.arange(d)))&3
    F=(-1j)**(digits@digits.T%4)/sqrt(g.M)
    n=np.bincount(rows@(1<<(2*np.arange(d))),minlength=g.M)
    p=n/N
    q,aux=coherent.simulate(g,n,detail=True)
    # Independent calculation with explicit relative reference and complete K blocks.
    C=F@np.diag(np.sqrt(p))@F.T
    e=np.zeros_like(C)
    scores=((-1j)**(digits@rows.T%4)).sum(1)
    assert np.max(abs(scores/N-aux['mom']))<1.e-10
    keep=abs(scores)**2>=N*log(g.M);keep[0]=True
    sub=((digits[:,None,:]-digits[None,:,:])%4)@(1<<(2*np.arange(d)))
    for k in X:
        w=np.eye(g.M)[:,X^(0 if keep[k] else k)]
        idx=sub[k],X
        e[idx]=F@(w@(F.conj().T@C[idx]))
    block=(abs(F.conj().T@e@F.conj())**2).sum(1)
    assert np.max(abs(q-block))<1e-11
    if not erase:
        lab=np.c_[np.where(keep,0,X),scores.real,scores.imag]
        ids=np.unique(lab,axis=0,return_inverse=True)[1]
        q=(abs(F.conj().T@(aux['c'][:,None]*np.eye(g.M)[ids]))**2).sum(1)
    return q
def search_expected(rows,lim,t):
    n,d=rows.shape;r=d-1;D=1<<r;w=(2*n).bit_length();L=1<<w
    b=np.arange(D);h=np.c_[np.ones(D,int),1-2*((b[:,None]>>np.arange(r))&1)]
    z=(1j**(h@rows.T%4)).sum(1);a=z.real.astype(int);v=z.imag.astype(int)
    mark=a*a+v*v>=lim;s=int(mark.sum())
    W=float(np.sin((2*t+1)*np.arcsin(sqrt(s/D)))**2)
    ids=b+D*(mark.astype(int)+2*((a%L)+L*(v%L)))
    pr=np.where(mark,W/max(1,s),(1.-W)/max(1,D-s))
    return dict(zip(ids,pr)),s,W
def run(save=False):
    directory=Path('demo');directory.mkdir(exist_ok=True)
    err=[];meta=[]
    def check(name,raw,Q,prob,misc):
        path=directory/(name+'.qasm')
        if save:path.write_text(Q)
        else:assert path.read_text()==Q
        s=path.read_text();p,state=device.simulate(s);ops=s.splitlines()
        qubits=int(re.search(r'\d+',ops[2]).group());m=int(re.search(r'\d+',ops[3]).group())
        count=Counter(l.split('(')[0].split(' ')[0] for l in ops[4:-m])
        if isinstance(prob,dict):
            target=np.zeros_like(p)
            for i,v in prob.items():target[i]=v
            prob=target
        e=max(abs(p-prob));err.append(e);assert e<2e-11
        if not name.endswith('record'):
            allowed=2*m if name.startswith('filter') else m
            assert all(i>>allowed==0 for i in state)
        print(name,'qubits',qubits,'ops',sum(count.values()),count,'max error',e,misc,flush=True)
        meta.append(dict(name=name,rows=raw.tolist(),qubits=qubits,measured=m,ops=dict(count),max_error=e,
            outcomes={str(i):v for i,v in enumerate(p) if v>1e-13},**misc))
        return p
    rng=np.random.default_rng(280106)
    # Generate an exact four-bin joint constraint, then add two off-constraint observations.
    a=np.indices((4,4)).reshape(2,-1).T
    x=np.c_[(-a[:,0]+a[:,1]+1)%4,a];x[-2:,0]=(x[-2:,0]+[1,2])%4
    f=check('filter_joint',x,gates.all_modes(x),full(x,True),{})
    b=check('filter_record',x,gates.all_modes(x,False),full(x,False),{})
    print('TV from failing to erase',.5*abs(f-b).sum(),'TV from uniform',.5*abs(f-1/64).sum())
    for i in (0,1):
        y=rng.integers(4,size=(8,2+i))
        check('filter_random'+str(i),y,gates.all_modes(y),full(y,True),{})
    for k,(rows,lim) in enumerate(((x,112),(rng.integers(4,size=(16,4)),70),(np.zeros((8,4),int),32),
            (np.indices((4,4)).reshape(2,-1).T,100),(np.zeros((8,3),int),70))):
        if k==1:rows[:,0]=(rows[:,1]+rows[:,2]+rows[:,3]+rng.choice([0,1],size=16))%4
        t=gates.rounds(1<<(rows.shape[1]-1))
        q,s,W=search_expected(rows,lim,t)
        check('search_'+str(k),rows,gates.search_model(rows,lim),q,dict(limit=lim,t=t,s=s,W=W,even=int(((rows.sum(1)%2)==0).sum())))
    print('max gate error',max(err))
    if save:(directory/'inputs.json').write_text(json.dumps(meta,indent=1))
    else:
        z=json.loads((directory/'inputs.json').read_text())
        assert [(x['name'],x['rows'],x['ops']) for x in z]==[(x['name'],x['rows'],x['ops']) for x in meta]
if __name__=='__main__':
    import sys
    run('--save' in sys.argv)
