"""Check the derived shell response, the observation-only gain and the gate demonstration."""
from pathlib import Path
import numpy as np
from scipy.linalg import helmert
import json
from roots import Grid
import study,scales as sc,scale_gates as gates,device,truth,protected
def sparse_powers(g,cells,p):
    """Shell energy from pairwise Dirichlet kernels. No length-D spectrum."""
    f=np.array([[(int(c)>>(j*g.bits))%(g.B) for j in range(g.d)] for c in cells])
    z=np.abs(f[:,None,:]-f[None,:,:]);x=z/g.B
    cumulative=[1.]
    for j in range(g.bits):
        r=1<<j
        if 2*r==g.B:K=g.B*(z==0)
        else:K=(2*r+1)*np.sinc((2*r+1)*x)/np.sinc(x)
        cumulative.append(float(p@np.prod(K,axis=-1)@p))
    return np.diff(cumulative)
def theory():
    rng=np.random.default_rng(17656);e=[];aerr=[];opt=[];ntry=0
    for g in [Grid(2,3),Grid(3,2),Grid(2,4),Grid(4,3),Grid(6,2)]:
        for _ in range(12):
            n=rng.multinomial(30,np.ones(g.M)/g.M)
            m,E,V,S=sc.powers(g,n);a=n.sum()/(n.sum()+.5*g.M)
            cells=np.flatnonzero(n)
            e.append(np.max(abs(E-sparse_powers(g,cells,n[cells]/n.sum()))))
            g0=sc.gains(g,n)[1:]
            def risk(y):return S*(1-a*y)**2+V*(a*y)**2
            opt.append(float(np.max(risk(g0)-risk(np.linspace(0,1,2001)[:,None]).min(0))))
            h=n/n.sum();q=rng.dirichlet(np.ones(g.M))
            A=4*(1-np.sqrt(h))@np.sqrt(q)+2*np.sum((np.sqrt(q)-1)**2)
            aerr.append(abs((A-(2*g.M-2))/4-sc.score(q,h)));ntry+=1
    print(ntry,'sparse shell energy vs FFT max error',max(e),'escort validation max discrepancy',max(aerr),'gain risk excess over grid',max(opt))
    assert max(e)<1.e-10 and max(aerr)<1.e-10 and max(opt)<1.e-10
    # Exact multinomial expectations for all count vectors at N=5 on a four-cell grid.
    from itertools import product
    from scipy.stats import multinomial
    g=Grid(1,2);p=np.array([.27,.2,.32,.21]);N=5
    m,S,_,_=sc.powers(g,100*p)
    E=np.zeros_like(S);V=np.zeros_like(S);U=np.zeros_like(S)
    for v in product(range(N+1),repeat=4):
        if sum(v)!=N:continue
        n=np.array(v);w=multinomial.pmf(n,N,p);_,a,b,c=sc.powers(g,n)
        E+=w*a;V+=w*b;U+=w*c
    assert np.allclose(U,S) and np.allclose(V,(m-S)/N)
    print('enumerated 56 count vectors, largest bias in estimated signal or noise',max(abs(U-S).max(),abs(V-(m-S)/N).max()))
def response():
    g=Grid(2,3);D=g.M;shape=(g.B,)*g.d;u=np.ones(D)/np.sqrt(D)
    gain=np.array([1.,.93,.5,.07]);ang=sc.theta(g,gain)
    errs=[];ev=[]
    for mode in ['AB','wide']:
        for h in helmert(D):
            def f(t):return protected.fold(g,sc.state(g,(u+t*h)/np.sqrt(1+t*t),ang,mode))
            h0=2*u*np.fft.fftn(np.fft.ifftn(h.reshape(shape))*gain[sc.bands(g)].reshape(shape)).real.ravel()
            t=1.e-5
            errs.append(max(abs((f(t)-f(-t))/(2*t)-h0)))
        # Three normalized harmonics, chosen from distinct shells.
        for j,k in enumerate((1,2,4),1):
            h=np.cos(2*np.pi*(np.arange(D)%8)*k/8);h/=np.linalg.norm(h)
            tt=1.e-5;ev.append(((f(tt)-f(-tt))/(2*tt))@h*np.sqrt(D)/2)
    print('directional derivatives',len(errs),'max absolute error',max(errs),'measured gains AB / wide',np.round(ev,9))
    assert max(errs)<1.e-8
def demo():
    g=Grid(2,2);D=g.M;i=np.arange(D)
    a=np.cos(2*np.pi*(i%4)/4);b=(-1.)**(i//4)
    a/=np.linalg.norm(a);b/=np.linalg.norm(b);u=np.ones(D)/np.sqrt(D)
    s=u+.12*(a+b)/np.sqrt(2);s/=np.linalg.norm(s)
    rng=np.random.default_rng(3423)
    X=truth.data('curve',g,2048,39741);n=g.counts(X)
    z=np.arange(D**2);x=gates.decode(g,z)
    cases=[('scale_open',s,[1,1,1],'AB'),('scale_low',s,[1,.9,.1],'AB'),('scale_high',s,[1,.1,.9],'AB')]
    for mode in ['AB','wide']:cases.append(('scale_'+mode,np.sqrt(sc.pilot(n)),sc.gains(g,n),mode))
    rec={}
    for name,s,gain,mode in cases:
        angle=sc.theta(g,gain);program=gates.compile(g,s,angle,mode)
        Path(name+'.qasm').write_text(program)
        p,state=device.simulate(program);assert max(state)<D**2
        law=np.bincount(x,weights=p,minlength=D)
        target=protected.fold(g,sc.state(g,s,angle,mode))
        assert max(abs(law-target))<1.e-11
        low=np.cos(2*np.pi*(x%4)/4);high=(-1.)**(x//4)
        read=[float(p@low),float(p@high)]
        print(name,'gains',np.round(gain,6),'moments',np.round(read,8),gates.gatecounts(program))
        rec[name]=dict(gain=list(gain),mode=mode,moments=read,law=law.tolist(),qasm=gates.gatecounts(program))
    Path('witness.json').write_text(json.dumps(rec,indent=2))
    draws=[]
    def run(code,L):
        p,state=device.simulate(code)
        assert max(state)<D**2;draws.append(L)
        return rng.choice(len(p),size=L,p=p/p.sum())
    q,k=study.estimate(g,X,run);assert len(draws)==8 and abs(sum(q)-1)<1.e-10
    print('full small controller, chosen policy',k,'raw shots',sum(draws),'output sum',q.sum())
if __name__=='__main__':theory();response();demo()
