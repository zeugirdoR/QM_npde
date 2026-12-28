"""Audit saved records. Compare repeated-depth and independent timing passes."""
import json
from pathlib import Path
import numpy as np
import analyze, longer, controller

def read(fn):
    return json.loads(Path(fn).read_text())
def run():
    r=analyze.read();depth=read('depth.json');host=read('host.json')
    assert len(depth)==len(host)==320
    assert {x['seed'] for x in depth}=={x['seed'] for x in host}=={x['seed'] for x in r}
    data={x['seed']:x for x in r}
    for v in depth:
        row=data[v['seed']]
        assert abs(v['scores']['1']['H']-row['scores']['memory']['H'])<1.e-10
        assert abs(v['scores']['fast']['H']-row['scores']['fast']['H'])<1.e-10
    for row in r:
        for k,t in row['clocks'].items():
            assert len(t)==3 and min(t)>0 and np.median(t)==row['scores'][k]['ms']
        for s in row['scores'].values():assert 0<=s['H']<=1
    z=[x for x in r if x['cohort']=='main']
    assert len(z)==256 and all(len(g)==32 for _,_,g in analyze.strata(z))
    for k in ['memory','sampled','fast','prior','fresh']:
        print(k,'mean H',analyze.vec(z,k).mean(),'median CPU ms',np.median(analyze.vec(z,k,'ms')))
    for k in ['memory','sampled']:
        good=analyze.vec(z,k)<analyze.vec(z,'fast')
        speed=analyze.vec(z,k,'ms')<analyze.vec(z,'fast','ms')
        print(k,'minus fast',analyze.stat(z,k,'fast'),'wins H, CPU, both',good.sum(),speed.sum(),(good&speed).sum())
    tape=read('small_fit.json')
    assert len(tape)==18 and all(sum(x['counts'])==4096 for x in tape)
    longer.report(depth)
    controller.summarize(host)
    print('Record checks passed.')
if __name__=='__main__':run()
