"""Independent dense checks, intermediate growth, signed-branch simulator, and raw law."""
import numpy as np
from scipy.linalg import hadamard
from pathlib import Path
import correlation as co, cor_gate, cor_gate_check, chip, device, ladder, sectors, truth
from roots import Grid

def raw(y):
    R,D=y.shape;m=D.bit_length()-1
    f=co.W(co.W(y).T).T
    a,b,c=np.ogrid[:D,:D,:D]
    v=(b^((c>>1)|((c&1)<<(m-1))))&(R-1)
    return np.sqrt(R)/D*f[v,a^b^c]

def symmetric(P,tau):
    # Sum over the conserved offset X eigenvalues. Do not build the full D x R vector.
    y=np.zeros(P.D);k=np.arange(P.D)
    for code,amp in enumerate(co.W(P.h)):
        u=P.c
        for i,d,t in P.specs(tau):
            j=k^d;a=(t-t[j])*.5*(-1)**((code>>i)&1)
            u=np.cos(a)*u-np.sin(a)*u[j]
        y+=amp*amp*co.W(u)**2
    return y

def once(P,tau):
    # Independent exact branching in X for a never-revisited memory.
    v=[P.c];p=P.p;k=np.arange(P.D)
    for i,d,t in P.specs(tau,'once'):
        j=k^d;c=np.cos(t);s=np.sin(t);nv=[]
        for u in v:
            a=np.sqrt(1-p)*c*u-np.sqrt(p)*s*u[j]
            b=np.sqrt(p)*c[j]*u+np.sqrt(1-p)*s[j]*u[j]
            nv.extend([(a+b)/np.sqrt(2),(a-b)/np.sqrt(2)])
        v=nv
    return co.read(np.array(v))

def validate():
    errors={};rng=np.random.default_rng(624152)
    def test(key,x,y):
        e=float(np.max(abs(x-y)));errors[key]=max(errors.get(key,0),e)
        assert e<2.e-8,(key,e)
    total=0
    for m in (4,5,6,8,10,12):
        D=1<<m
        for it in range(4):
            s=rng.random(D);b=rng.random(D)
            if it==1:s[::3]=0
            if it==2:s[:]=1
            s/=np.linalg.norm(s)
            if it==3:s,_=co.coarse(s)
            P=co.Plan(s,b);tau=1.;k=np.arange(D)
            # Independent first variation, common multiplier of the clipped table.
            h=1.e-5
            def pert(h):
                y=P.h[:,None]*P.c
                for i,d,t in P.specs(tau):co.apply(y,i,d,h*t)
                return co.read(y)
            z=sum(g@t for (_,_,g,M),(_,_,t) in zip(P.a,P.specs(tau)))
            test('raw derivative', (pert(h)-pert(-h))/(2*h), 2*s*co.W(P.velocity(tau)))
            if np.min(s)>1.e-6:
                test('empirical derivative', (sectors.score(pert(h),P.b)-sectors.score(pert(-h),P.b))/(2*h), -z)
            for i,d,t in P.specs(tau):
                assert d not in (0,1<<i,1<<((i+1)%m))
            test('classical one-pass',once(P,tau),P.law(tau,'once'))
            test('classical X branches',symmetric(P,tau),co.sym_law(P,tau))
            priority=list(map(int,rng.permutation(m)))
            if m<=8:
                seq=[]
                for idx,group in ladder.stages(P.c,priority):
                    seq+=group
                    include=seq+[('ry',0.,m-1)]
                    p,v=device.simulate(chip.export(include,m))
                    expected=np.zeros(D);expected[idx]=P.c[idx]/np.linalg.norm(P.c[idx])
                    test('all nested prefixes',np.array([v.get(i,0.) for i in range(D)]),expected)
            if m>5:continue
            phys,q=cor_gate_check.physical(P.c,P.l,P.p,P.specs(tau))
            state=P.state(tau);a=raw(state)
            test('encoded raw amplitude',phys,a.ravel(order='F'));test('XOR law',q,co.read(state))
            # Check every equal-character pair. Correlations can survive at unequal characters.
            W=hadamard(D)
            for axis in range(3):
                marg=(a*a).sum(axis)
                test('pair moment',np.diag(W@marg@W.T)[1:],0.)
                test('arm probability',marg.sum(0),1./D)
            test('connected triple',np.einsum('ia,ib,ic,abc->i',W,W,W,a*a,optimize=True),W@q)
            for text in (cor_gate.qasm(P.c,P.l,P.p,P.specs(tau)),ladder.qasm(P,tau,priority)):
                prob,v=device.simulate(text)
                test('gate prediction',prob,phys**2)
                test('gate amplitudes',np.array([v.get(i,0.) for i in range(D**3)]),phys)
                total+=1
    print('Gate comparisons on learned models',total)
    for name,x in errors.items():print(name,x)
    # A small fitted circuit plus direct and explicit growth variants.
    g=Grid(2,2);X=truth.data('curve',g,256,71403);s,b,*_=sectors.pilots(g,X);P=co.Plan(s,b)
    print('Small example',g,'||s-b||',np.linalg.norm(s-P.b),'ideal law',P.law(1.))
    for file,text in [('correlation_fit.qasm',ladder.qasm(P,1.,ladder.order(2,2))),
                      ('correlation_compact.qasm',cor_gate.qasm(P.c,P.l,P.p,P.specs(1.)))]:
        prob,v=device.simulate(text)
        test('example',np.bincount(cor_gate.decode(np.arange(len(prob)),g.m),weights=prob),P.law(1.))
        print(file,'gates',len(text.splitlines())-4-3*g.m,'max error',errors['example'])
        Path(file).write_text(text)
if __name__=='__main__':validate()
