from pathlib import Path
from collections import Counter
from fractions import Fraction
import json,numpy as np
from roots import Grid
import filter,circuit,device,compressed
def test(g,n,R,levels,exact,example=None,check=False):
    n=np.asarray(n)
    text=circuit.export(g,n,R,levels,exact)
    raw=filter.state(filter.spectrum(g,n),R);s=raw@raw
    ref=filter.law(raw,None if exact else 3**levels)
    q,amp,bad=compressed.run(text)
    if g.m<=2:
        uncompressed,_=device.simulate(text)
        assert np.max(abs(uncompressed-q))<1.e-10
    leak=0. if exact else (1-s)**(3**levels)
    good=np.sqrt((1-leak)/s)*raw
    az=np.angle(np.vdot(good,amp))
    err=[float(v) for v in (max(abs(ref-q)),max(abs(amp*np.exp(-1j*az)-good)),abs(bad-leak))]
    assert max(err)<1.e-10,err
    if example:
        path=Path('demo')/(example+'.qasm')
        if check:assert path.read_text()==text
        else:path.write_text(text)
        ops=Counter(op[0] for op in circuit.construct(g,n,R,levels,exact))
        print(example,text.splitlines()[2],sum(ops.values()),dict(ops),'error',max(err))
    return err,q
def run(check=False):
    g=Grid(2,1);errs=[]
    for i,y in enumerate([[1,3,2,10],[0,10,0,10],[0,4,0,16],[1,0,0,0],[1,1,1,1]]):
        for lev,exact in [(0,False),(2,False),(0,True)]:
            name=('small_exact' if exact else ('small_T9' if lev else None)) if not i else None
            errs.append(test(g,y,8,lev,exact,name,check)[0])
    errs.append(test(Grid(1,2),[1,4,3,1],4,1,False)[0])
    g=Grid(2,3);n=np.zeros(64,int);n[[0,3]]=32
    assert filter.scale(g,64)==8
    err,q=test(g,n,8,2,False,'heat_witness',check);errs.append(err)
    d=json.loads(Path('hull/values.json').read_text())['T9']
    assert max(abs(q[[1,2]]-float(Fraction(d['near']))))<1.e-10
    assert max(abs(q[[5,6]]-float(Fraction(d['far']))))<1.e-10
    answers=np.random.default_rng(139460).multinomial(4096,q/q.sum())
    result=dict(seed=139460,training_counts=n.tolist(),probabilities=q.tolist(),all_outcomes=answers.tolist(),
                near=int(answers[1]+answers[2]),far=int(answers[5]+answers[6]),total=int(answers.sum()))
    path=Path('demo/outcomes.json')
    if not check:path.write_text(json.dumps(result,indent=1))
    else:
        saved=json.loads(path.read_text())
        assert max(abs(q-np.array(saved.pop('probabilities'))))<1.e-10
        result.pop('probabilities');assert saved==result
    print('Near, far, all',result['near'],result['far'],result['total'],'mean score',(result['far']-result['near'])/4096)
    print('Programs',len(errs),'max errors in address probabilities, clean amplitudes and leakage',np.max(errs,axis=0))
if __name__=='__main__':run()
