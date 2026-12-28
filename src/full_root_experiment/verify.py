from pathlib import Path
from collections import Counter
from math import pi
import numpy as np,json
import gates,device,model
from roots import Grid
def test(g,z,t,mode,levels=2,example=None,check=False):
    b=model.amplitudes(g,np.bincount(z,minlength=g.M))
    q,p,bad=model.packet(g,b,t);packet=(q,p,bad)
    target=b.ravel()**2 if mode=='raw' else q if mode=='exact' else model.fixed(packet,levels)
    text=gates.export(g,z,t,mode,levels)
    v=device.simulate(text).reshape(-1,1<<g.d,2,g.M)
    prob=(abs(v)**2).sum(axis=(0,1,2));good=v[0,0,0]
    purity=1.-(1.-p)**(3**levels) if mode=='fixed' else 1.
    ref=(b.ravel() if mode=='raw' else np.sqrt(q))*np.sqrt(purity)
    angle=np.angle(np.vdot(ref,good));a=good*np.exp(-1j*angle)
    error=[float(x) for x in [np.max(abs(a-ref)),np.max(abs(prob-target)),abs(1.-np.sum(abs(v[0,:,0])**2)),abs(purity-np.sum(abs(good)**2))]]
    if max(error)>1.e-10:raise AssertionError((mode,g,t,p,error))
    if example is not None:
        f=Path('demo')/(example+'.qasm')
        if check:assert f.read_text()==text
        else:f.write_text(text)
        ops=Counter(op[0] for op in gates.compile_ops(g,z,t,mode,levels))
        print(example,dict(ops),'good mass',purity)
    return error,prob
def run(check=False):
    folder=Path('demo');folder.mkdir(exist_ok=True)
    z=np.array([0,1,0,5,5,1,14,11,5,0,3,0],np.int64);g=Grid(2,2)
    t=model.tau(g,len(z));rng=np.random.default_rng(25803);Q={};err=[]
    tests=[('raw',0),('exact',0),('fixed',0),('fixed',1),('fixed',2)]
    for mode,l in tests:
        name=mode if mode!='fixed' else 'level'+str(l)
        e,y=test(g,z,t,mode,l,name,check)
        err.append(e)
        Q[name]=dict(prob=y.tolist(),all_counts=rng.multinomial(4096,y).tolist())
        assert sum(Q[name]['all_counts'])==4096
    save=dict(ids=z.tolist(),d=2,bits=2,tau=t,tests=Q,seed=25803)
    if check:
        old=json.loads((folder/'outcomes.json').read_text())
        for key in Q:
            assert np.allclose(Q[key]['prob'],old['tests'][key]['prob'],rtol=0,atol=1.e-11)
            assert Q[key]['all_counts']==old['tests'][key]['all_counts']
    else:(folder/'outcomes.json').write_text(json.dumps(save,indent=1))
    # Include sparse, low-success and duplicate records, plus an axis with 8 bins.
    for d,b,N,t in [(1,3,7,.19),(2,1,9,.6),(3,1,7,.21),(2,2,1,3.),(1,1,9,0.),(2,1,24,.37)]:
        g=Grid(d,b);z=rng.integers(g.M,size=N)
        for mode,l in tests:err.append(test(g,z,t,mode,l)[0])
    print('Programs',len(err),'max errors in root amplitudes, outcome law, garbage mass and flag mass',np.max(err,axis=0))
    # Reordering is permitted only with newly computed historical counts.
    g=Grid(2,2);z=rng.integers(g.M,size=100)
    c=list(model.pulses(z));b=model.drive(z,g.M)
    def apply(seq):
        x=np.zeros(g.M);r=1.
        for i,a in seq:r,x[i]=r*np.cos(a)-x[i]*np.sin(a),x[i]*np.cos(a)+r*np.sin(a)
        return np.r_[x,r]
    assert max(abs(model.drive(z[::-1],g.M)-b))<1.e-12
    rev=np.linalg.norm(apply(c)-apply(c[::-1]))
    print('Reversing frozen data pulses, final state norm difference',rev)
if __name__=='__main__':run()
