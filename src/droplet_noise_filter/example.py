"""Regenerate four fitted circuits and check their full address laws."""
import numpy as np,device,estimator,truth
from roots import Grid
from pathlib import Path
g=Grid(3,2)
X=truth.data('joint',g,1024,537127)
fit=estimator.learn(X,2)
print('3 variables, 64 cells, 1024 observations, generator masks',fit.shifts)
assert fit.shifts==[34,40]
for mode in ('coherent','dephased','retuned','one'):
    s=fit.qasm(mode)
    Path('noise_'+mode+'.qasm').write_text(s)
    law,_=device.simulate(s)
    err=max(abs(law-fit.law(mode)))
    delta=np.linalg.norm(np.sqrt(law)-np.sqrt(fit.p))/np.sqrt(2)
    print(mode,s.splitlines()[2],'logical gates',len(s.splitlines())-4-g.m,'max error',err,'H from input',delta)
    assert err<1.e-12
    if mode!='dephased':assert max(abs(law-fit.law()))<1.e-12
q=fit.law();d=fit.law('dephased')
diff=q-d
print('TV between coherent and midpoint-dephased',.5*np.sum(abs(diff)))
u=np.argmax(abs(np.array([sum(diff[j]*(-1)**((j&i).bit_count()) for j in range(g.M)) for i in range(g.M)])))
chi=np.array([(-1)**((int(u)&j).bit_count()) for j in range(g.M)])
print('largest residual character',u,'input, coherent, dephased',chi@fit.p,chi@q,chi@d)
rng=np.random.default_rng(9327)
sample=fit.sample(200000,rng)
hist=dict(zip(*np.unique(sample,return_counts=True)))
y=fit.from_counts(hist,True)
assert max(abs(y-q))<.002
assert np.array_equal(y,fit.from_counts({format(k,'06b'):v for k,v in hist.items()},True))
print('Pooled maximum error, 200000 simulated samples',max(abs(y-q)))
