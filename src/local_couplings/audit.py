"""Check the saved records, from input IDs to unconditional probability tables."""
from pathlib import Path
import json,numpy as np
import summarize, tensor_control,device,followup,shot_curve,interpret
def load(fn):return json.loads(Path(fn).read_text())
def audit():
    r=summarize.read();z=[x for x in r if x['cohort']=='main']
    assert len(z)==256 and all(len(group)==32 for _,_,group in summarize.parts(z))
    h=load('host.json');x=load('followup.json');cur=load('shot_curve.json')
    assert [row['seed'] for row in z]==[row['seed'] for row in h]
    orig=[row for row in x if row['group']=='reuse']
    assert [row['seed'] for row in orig]==[row['seed'] for row in z]
    assert all(abs(a['scores']['joint']['H']-b['scores']['joint']['H'])<1.e-8 for a,b in zip(z,orig))
    rep=[row for row in x if row['group']=='fresh']
    assert len(rep)==len(cur)==64 and len({row['seed'] for row in rep+r})==384
    for row,trace in zip(rep,cur):
        assert row['seed']==trace['seed']
        assert abs(row['scores']['shots']['H']-trace['H']['65536'])<1.e-10
    tape=load('raw_counts.json')
    assert len(tape)==8 and all(sum(t)==65536 for t in tape)
    for name in ['ridge','mixture']:
        p,v=interpret.simulate(Path(name+'.qasm').read_text().splitlines())
        assert max(abs(p-load(name+'_fit.json')['p']))<1.e-10
    summarize.report(z)
    tensor_control.report(r,load('tensor.json'))
    device.report(h);followup.report(x);shot_curve.report(cur)
    print('Archived record checks passed.')
if __name__=='__main__':audit()
