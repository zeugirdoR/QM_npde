"""Recheck all serialized programs and compare saved and newly computed results."""
from pathlib import Path
import numpy as np,json
import report,bench,scaling,paths,check,tensor,prefix,programmable,truth,channels as ch,classic
from roots import Grid

def run():
    check.run();programmable.run();paths.check();tensor.check();prefix.validate();scaling.triplet_check()
    z=report.read();u=json.loads(Path('stress.json').read_text())
    assert len(u)==len(z)==256
    for r,f in zip(z,u):
        assert r['seed']==f['seed']
        m=f['metrics']
        assert abs(r['stats']['shots']['H']-m['shots65536'])<1.e-10
        for i in '1234':
            assert m['simH'+i]<=m['bound'+i]+1.e-11
            assert abs(m['risk'+i]-r['stats']['full']['H'])<=m['simH'+i]+1.e-10
    for (law,N),sub in report.groups(z):
        r=sub[0];g=Grid(r['d'],r['bits']);W=truth.continuous_weights(law,g)
        y=bench.trial(law,g,N,r['seed'],W,1)
        for k in bench.KEYS:assert abs(y['stats'][k]['H']-r['stats'][k]['H'])<1.e-10
        X=truth.data(law,g,N,r['seed']);t,ops=ch.estimate(g,X,info_only=True)
        inv=scaling.resource(g,g.counts(X),t,ops,True)
        s=u[z.index(r)]['metrics'];assert all(inv[k]==s[k] for k in inv)
    # Verify the 48-variable estimate against independent rebuilds of the fit and tensor truncation.
    r=json.loads(Path('tensor.json').read_text())[-1];assert r['cap']==64 and r['d']==48 and r['law']=='chain'
    d=48;N=1024;rng=np.random.default_rng(130241+d)
    x=rng.integers(4,size=(N,d));x[:,1:]=(x[:,:1]+np.cumsum(rng.choice(4,size=(N,d-1),p=[.45,.25,.05,.25]),axis=1))%4
    t,ops=paths.sparse_fit(x,4)
    _,e,_=tensor.fit(d,ops,64)
    assert abs(e-r['H_bound'])<1.e-9 and e<.00081 and len(ops)==1120
    k=7;g=Grid(k,2)
    p=np.prod(np.array([.45,.25,.05,.25])[np.diff(check.lab(g),axis=1)%4],1)/4
    q=ch.convolve(ch.empirical(g,g.counts((x[:,:k]+.5)/4)),np.fft.fftn(prefix.kernel_prefix(d,4,t,ops,k)))
    f=classic.fit((x+.5)/4,2)
    v=np.eye(4);Q=np.array([.45,.25,.05,.25])[(np.arange(4)[None,:]-np.arange(4)[:,None])%4]
    for parent,child,tab in f.factors:
        assert parent==child-1
        v=v@(np.diag(np.sqrt(tab/16)) if parent<0 else np.sqrt(Q*tab/4))
    a=json.loads(Path('prefix.json').read_text())[-1]
    assert abs(np.sqrt(1-v.sum())-a['forest_full'])<1.e-11 and abs(check.h(q,p)-a['H_lower'])<1.e-11
    print('PASS. All 256 records, 96 model refits, eight compiler inventories and the 48-variable comparison.')
if __name__=='__main__':run()
