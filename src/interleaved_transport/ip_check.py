"""Cross-check native table, joint streaming sampler and OpenQASM at gate level."""
from ip_jobs import *
from ip_gate import build,verify
def check():
    check_seeds()
    rng=np.random.default_rng(269349);n=0;num=0;gate=0.;joint=0.;masked=0.;fitted=0.
    for d,b in [(2,1),(3,1),(2,2),(3,2)]:
        g=Grid(d,b);m=g.m;D=g.M
        for mode in ['cz','cs']:
            for K in [1,2]:
                s=Pulse(mode,.67,.44,K)
                T=table(g,s)
                for j in range(2):
                    x,y=map(int,rng.integers(D,size=2))
                    args=x,y,m,b,s.a,s.u,K,s.phase()
                    p=np.arange(D*D,dtype=np.int32)
                    mass=stream(g,s,x+0*p,y+0*p,7,forced=p)
                    probs,state=verify.logical(*args)
                    if m<=4:
                        raw=verify.physical(build.circuit(*args),m)
                        gate=max(gate,abs(np.array(raw[0])-T[x+D*y]).max())
                    joint=max(joint,abs(mass-abs(np.array(state))**2).max(),abs(mass.sum()-1),abs(T[x+D*y]-probs).max())
                    n+=D**2
        if m<=4:
            for K in [2,3]:
                for mode in ['cz','cs']:
                    s=Pulse(mode,.65,0.,K);x,y=1,2
                    args=x,y,m,b,s.a,s.u,K,s.phase()
                    for key,A in [('stages',table(g,cut(s))),('deph',table(g,replace(s,mode='deph'))),('mid',midpoint(g,s))]:
                        expected=verify.segmented(*args,mode=key)
                        masked=max(masked,abs(A[x+D*y]-expected).max())
    for n0 in ds.SIZES:
        g=Grid(2,2)
        for key in ['multi','single','two','three','grow']:
            s,l=parameters(g,n0,key)
            X=rng.random((n0,2));x,y,weight,asm=program(X,2,rng,key)
            assert l==weight and asm.count('measure ')==g.m
            q,state,counts=verify.physical(asm,g.m)
            expected=table(g,s)[x+y*g.M]
            fitted=max(fitted,max(abs(q-expected)));num+=1
    print('Joint entries',n,'worst error incl. normalization',joint)
    print('Gate and mask errors',gate,masked,'fitted programs',num,'max',fitted)
    assert max(joint,gate,masked,fitted)<2e-12
    # One fixed 24-qubit program. Check full window vs a separate sparse fixed-N sector over 12 address bits.
    g=Grid(4,3);x,y=257,4
    from itertools import combinations
    labels=np.array([sum(1<<i for i in comb) for comb in combinations(range(24),3)],np.int32)
    for mode in ['cz','cs']:
        s=Pulse(mode,.48,1.,2)
        mass=stream(g,s,x+labels*0,y+labels*0,0,labels)
        # Simulate *only* the three-excitation sector in physical chain order.
        def chain(z):
            return sum(((z>>(j+r*12))&1)<<(2*h+r) for h in range(12) for r in (0,1) for j in [3*(h%4)+h//4])
        w=np.array([chain(int(z)) for z in labels]);psi=(labels==x+y*4096).astype(complex)
        phase=np.exp(1j*s.phase()*np.array([int(v&(v>>1)).bit_count() for v in w]))
        index={v:j for j,v in enumerate(w)}
        from ip_moments import stages
        for r in range(2):
            gates=stages(12,s.a,r,s.u,3)
            for rev in [False,True]:
                if rev:psi*=phase
                for i,t0 in (reversed(gates) if rev else gates):
                    a=np.flatnonzero(((w>>i)&3)==2);b=np.array([index[v^(3<<i)] for v in w[a]])
                    t1=-t0 if rev else t0
                    c,h=np.cos(t1),np.sin(t1)
                    psi[a],psi[b]=c*psi[a]-h*psi[b],h*psi[a]+c*psi[b]
        e=max(abs(mass-abs(psi)**2));print('24 qubits',mode,len(labels),'joint probabilities, worst error',e)
        assert e<1e-12 and abs(mass.sum()-1)<1e-11
    print('Independent circuit checks passed.')
if __name__=='__main__':check()
