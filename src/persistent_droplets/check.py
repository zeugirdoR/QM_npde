"""Compare the formula to gates, direct joint states, coherence controls and repeated kicks."""
from math import pi
from pathlib import Path
import json,numpy as np
import memory as mm, bath, circuit
from roots import Grid
from interpret import simulate
w=mm.PHASE

def tag(state,s,inv=False):
    M=len(s);ids=np.arange(M);c=s[:,None];t=np.sqrt(1-c*c)
    a,b=state
    if inv:b=b[ids[:,None],ids[:,None]^ids];t=-t
    x,y=c*a-t*b,t*a+c*b
    if not inv:y=y[ids[:,None],ids[:,None]^ids]
    return np.stack([x,y])

def cyc(x,s,delta):
    a,b=x
    u=tag([w*a,np.cos(delta)*b-1j*np.sin(delta)*b[:,::-1]],s,True)
    u[0]*=w
    return tag(u,s)

def dense(g,basis,c,s,mode):
    M=g.M;v=np.zeros((2,M,M),complex);v[0,:,0]=c
    v=tag(v,s)
    U=np.column_stack([bath.F(g,basis,e,True) for e in np.eye(M)])
    def read(v):return np.sum(abs(U@v)**2,axis=(0,2))
    if mode=='reset':
        answer=0.
        for z in v.transpose(0,2,1).reshape(-1,M):
            y=np.zeros_like(v);y[0,:,0]=z
            answer=answer+read(cyc(y,s,mm.KICK))
        return answer
    if mode=='fresh':return read(v)
    if mode=='dephase':
        a=v.copy();a[0]=0
        return read(cyc(a,s,mm.KICK))+read(cyc(v-a,s,mm.KICK))
    return read(cyc(v,s,0. if mode=='quiet' else mm.KICK))

def repeat(g,basis,c,s,rounds):
    M=g.M;v=np.zeros((2,M,M),complex);v[0,:,0]=c
    v=tag(v,s)
    a=np.array([s.copy(),np.zeros(M)],complex)
    b=np.array([np.sqrt(1-s*s),np.zeros(M)],complex)
    t=np.sqrt(1-s*s)
    for j in range(rounds):
        delta=mm.KICK*(1+.25*np.sin(j))
        v=cyc(v,s,delta)
        a=w*a;b=np.cos(delta)*b-1j*np.sin(delta)*b[::-1]
        delta0=(w-1)*(s*a+t*b)
        a+=s*delta0;b+=t*delta0
    pred=sum(abs(bath.F(g,basis,c*aa,True))**2 for aa in a)
    pred+=bath.diagonal(g,basis,np.sum(abs(c*b)**2,axis=0))
    pred+=2*mm.cross(g,basis,c*b[0]*(c*b[1])[::-1].conj()).real
    U=np.column_stack([bath.F(g,basis,e,True) for e in np.eye(M)])
    return np.max(abs(pred-np.sum(abs(U@v)**2,axis=(0,2))))

def run():
    rng=np.random.default_rng(2739);err=[];dense_err=[];repeated=[]
    for g in (Grid(2,1),Grid(2,2),Grid(1,4),Grid(3,2)):
        for b in bath.BASES:
            for delta in (0.,mm.KICK):
                n=rng.integers(0,28,g.M)
                k=(b,.85)
                lines=circuit.program(g,n,k,delta)
                p,vec=simulate(lines)
                mode='quiet' if delta==0 else 'memory'
                law=mm.refit(g,n,k,mode)
                err.append(float(max(abs(p-law))))
                if g==Grid(2,2) and delta==mm.KICK and b=='fourier':
                    Path('persistent_9q.qasm').write_text('\n'.join(lines)+'\n')
                    print('Fourier gate example counts',list(n),'key',k,'gates',len(lines)-4-g.m)
                if g.M<=16:
                    c=bath.F(g,b,bath.pilot(n));s=bath.survival(abs(c)**2,bath.exposure(g,n.sum(),k[1]))
                    for ctrl in ('quiet','memory','reset','dephase','fresh'):
                        dense_err.append(np.max(abs(mm.law(g,b,c,s,ctrl)-dense(g,b,c,s,ctrl))))
                    repeated.append(repeat(g,b,c,s,12))
    print('Circuit checks and max probability error',len(err),max(err))
    print('Dense joint and control checks and max error',len(dense_err),max(dense_err))
    print('12-return checks and max error',len(repeated),max(repeated))
    assert max(err+dense_err+repeated)<1.e-10
    from longer import path,DEPTHS
    g=Grid(2,2);n=rng.integers(0,25,g.M);errors=[]
    for basis in bath.BASES:
        for depth in DEPTHS:
            prog=circuit.program(g,n,(basis,.85),rounds=depth)
            y,_=simulate(prog)
            target=next(path(g,n,(basis,.85,depth)))[1]
            errors.append(max(abs(y-target)))
            if basis=='fourier' and depth==12:
                Path('twelve_returns.qasm').write_text('\n'.join(prog)+'\n')
                print('12-return Fourier counts',list(n),'cutoff .85, gates',len(prog)-4-g.m)
    print('Variable-depth circuit checks and max error',len(errors),max(errors))
    assert max(errors)<1.e-10
    s=np.array([1.,2**(-.5),.3,.4,.7,.5,.8,.1])
    A,D,B,C=mm.coefficients(s)
    h=len(s)-1
    env=np.zeros((len(s),2,len(s)),complex)
    for k in range(len(s)):
        env[k,0,0]=A[k];env[k,0,h]=D[k];env[k,1,k]=B[k];env[k,1,h^k]=C[k]
    e=env.reshape(len(s),-1);G=e@e.conj().T
    minor=abs(G[0,2]*G[1,3]-G[0,3]*G[1,2])
    print('Frozen s, trace distance before/after echo',s[1],abs(G[0,1]))
    print('Absolute off-diagonal tetrad',minor)
    s=np.linspace(0,1,257);A,D,B,C=mm.coefficients(s,0.)
    print('Zero-kick maximum cubic error',max(abs(abs(B)**2-(1-s*s)**3)))
    assert minor>1.e-6 and abs(G[0,1])>2**(-.5)
    n=np.array([15,18,3,2,13,12,3,5,2,1,14,13,4,3,13,14])
    ids=np.random.default_rng(272).permutation(np.repeat(np.arange(16),n))
    X=(((ids[:,None]>>np.array([0,2]))&3)+.5)/4
    g=Grid(2,2);rng=np.random.default_rng(53)
    def submit(path,S):
        p,v=simulate(path.read_text().splitlines())
        hist=rng.multinomial(S,p/p.sum())
        return {format(i,'04b'):int(a) for i,a in enumerate(hist)}
    a,key,log=circuit.fit_device(g,X,submit,4096)
    b,k,_,tape=mm.acquire(g,X,np.random.default_rng(53),4096)
    print('Full fit gate replay',key,len(log),sum(sum(t['counts']) for t in log),'max frequency error',np.max(abs(a-b)))
    assert len(log)==18 and key==k and np.array_equal(a,b)
    assert all(np.array_equal(t['counts'],r) for t,r in zip(log,tape))
    Path('small_fit.json').write_text(json.dumps(log,indent=1))
    Path('small_fit.qasm').write_text('\n'.join(circuit.program(g,n,key))+'\n')
if __name__=='__main__':run()
