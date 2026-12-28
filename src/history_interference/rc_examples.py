"""A transparent one-bit example and the complete mask ensembles of a 3D fit."""
import json,sys
from pathlib import Path
import numpy as np
import recombine as rc,rc_test as ev,rc_gates as gt,study,signed as sg
from roots import Grid
def run(save):
    outputs={};largest=[]
    def verify(name,args,**kwargs):
        text=gt.compile_qasm(*args,**kwargs)
        path=Path('rc_fit_'+name+'.qasm')
        if save:path.write_text(text)
        p=gt.replay(path.read_text())
        assert gt.inventory(text)==gt.inventory(path.read_text())
        largest.append(max(abs(gt.replay(text)-p)))
        outputs[path.name]=dict(gates=gt.inventory(text),probabilities=p.tolist())
        return p
    r=np.ones(2)/np.sqrt(2);u=np.array([-1.,1.])/np.sqrt(2)
    args=r,np.array([0.,1.]),[(u,np.pi/2,0.)],np.pi/4,0.,np.pi/4,0.
    p=np.array([verify('cancel_'+str(i),args,mask=i) for i in range(2)])
    print('Cancellation example',p,'mean',p.mean(0),gt.counts(2,1))
    np.testing.assert_allclose(p[0],[.5,.5],rtol=0,atol=2e-13)
    np.testing.assert_allclose(p.mean(0),[.25,.75],rtol=0,atol=2e-13)
    rng=np.random.default_rng(5911)
    X=rng.random((384,3));X[:,1]=(X[:,0]+.23*rng.normal(size=len(X)))%1.
    g=Grid(3,1);folds=sg.split(g,X);P=ev.policy()['net']
    for i,unit in enumerate(folds):
        args=rc.program(unit,P);q={k:v[0] for k,v in rc.laws(*rc.make(unit,P)).items()}
        codes=np.array([verify(f'{i}_mask_{j}',args,mask=j) for j in range(8)])
        a=verify(f'{i}_flip_A',args,flip_a=True);b=verify(f'{i}_flip_B',args,flip_b=True)
        for k,z in dict(net=codes[0],deph=codes.mean(0),reference=(codes[0]+a)/2,return_only=(codes[0]+b)/2).items():
            err=max(abs(z-q[k]));largest.append(err)
            print(i,k,'error %.3g'%err,'mass',z)
        print('Coherent cost',gt.counts(len(args[0]),len(args[2])))
    assert len(outputs)==22 and max(largest)<1.e-11
    if save:Path('rc_fit.json').write_text(json.dumps(outputs,indent=2))
    ref=study.read('rc_fit.json')
    for k,v in outputs.items():
        assert v['gates']==ref[k]['gates']
        np.testing.assert_allclose(v['probabilities'],ref[k]['probabilities'],rtol=0,atol=1.e-11)
    print('Largest observed deviation',max(largest))
if __name__=='__main__':run('--save' in sys.argv)
