"""Small learned circuit selected for observable noncommutation, outside risk study."""
import numpy as np,estimator as est,truth,device,pulse_gate,json
from roots import Grid
from pathlib import Path

def generate():
    g=Grid(2,2);X=truth.data('chain',g,128,90197)
    f=est.learn(X,g.bits);C=f.C
    x,u,v,z,w=C.info()
    print('Tilt',f.tilt,'projector ranks',C.wp.sum(),C.fq.sum())
    print('Commutator norm on input',np.linalg.norm(w-z))
    probs={'input':C.p}
    info={'observations':128,'seed':90197,'family':'chain','tilt':f.tilt,'walsh':np.flatnonzero(C.wp).tolist(),'fourier':np.flatnonzero(C.fq).tolist()}
    specs={k:f.spec(k) for k in ('coherent','dephased','reverse')}
    specs['reverse_dephased']=specs['reverse'][:2]+((1,),)
    specs['loop']=(C.loop(.75),0.,())
    specs['loop_dephased']=(C.loop(.75),0.,(1,2,3))
    # Order witness at maximum sensitivity. Separate from the fitted estimator.
    for name in ('coherent','dephased','reverse','reverse_dephased'):
        seq,tilt,dep=specs[name]
        specs['witness_'+name]=([(tag,np.pi/2) for tag,a in seq],0.,dep)
    for k,(seq,tilt,dep) in specs.items():
        text=pulse_gate.qasm(g,C.p,C.wp,C.fq,seq,tilt,dep)
        Path('overlap_'+k+'.qasm').write_text(text)
        y,_=device.simulate(text);target=C.law(seq,tilt,dep)
        err=max(abs(y-target));assert err<1.e-12
        print(k,text.splitlines()[2],len(text.splitlines())-4-g.m,'gates, max absolute error',err)
        probs[k]=target
    assert max(abs(est.classical(C)-probs['coherent']))<1e-12
    # Order-sensitive interference statistic chosen from the analytical sign.
    y=probs['coherent']-probs['dephased']-probs['reverse']+probs['reverse_dephased']
    delta=2*np.cos(f.tilt)*np.sin(.75)*np.sin(.5)*x*(w-z)
    assert max(abs(y-delta))<1.e-14
    ids=np.flatnonzero(delta>1.e-14)
    contrast=float(sum(y[ids]));print('Event',ids,'difference in differences',contrast)
    events={k:float(sum(v[ids])) for k,v in probs.items()}
    print('Predicted event probabilities',events)
    print('1000000 shots per circuit, independent ideal contrast SE',np.sqrt(sum(events[k]*(1-events[k]) for k in list(specs)[:4])/1.e6))
    a,b,c,d=[events['witness_'+k] for k in ('coherent','dephased','reverse','reverse_dephased')]
    assert abs(a-b-c+d-2*sum((x*(w-z))[ids]))<1.e-12
    print('Witness contrast',a-b-c+d,'SE at 10000 independent shots each',np.sqrt(sum(v*(1-v) for v in (a,b,c,d))/10000))
    info.update(witness_contrast=a-b-c+d,event=ids.tolist(),event_probability=events,contrast=contrast,ideal={k:v.tolist() for k,v in probs.items()})
    Path('example.json').write_text(json.dumps(info,indent=2))
    return info
if __name__=='__main__':generate()
