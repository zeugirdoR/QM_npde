"""Stress test the contraction at large local inverse purity, independent of the risk suite."""
import numpy as np,correlation as co
for m in (6,8,10,12,14):
    D=1<<m
    s=np.full(D,1./D);s[0]=np.sqrt(1-1./D+1./D**2)
    b=s.copy();b[(1<<np.arange(m))]+=.4/np.sqrt(m);b/=np.linalg.norm(b)
    P=co.Plan(s,b)
    Y=P.state(1.)
    marg=co.local(Y)
    eff=1./(marg*marg).sum(1)
    q=co.read(Y)
    delta=np.linalg.norm(s-np.sqrt(q))/np.sqrt(2)
    print('m',m,'rank',list((marg>1.e-14).sum(1)),'effective',np.round(eff,3),'H movement',delta,'bytes',Y.nbytes)
    assert eff.min()>.5*D and delta>1.e-6
