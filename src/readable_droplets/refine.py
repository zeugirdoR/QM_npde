"""Improve the tensor certificate with a larger bond and the mass of the variable part."""
import numpy as np,sys,json,time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import read_wide as rw, read_test as ev, readable as rd,study,all_mps
from experiment import H,average,comp
def job(r):
    _,_,f,w=rw.fit_row(r);alpha,edges=f.circuit(ev.policy()['net'])
    res=dict(r['res']);info=dict(r['info'])
    contraction=min(1.,2*np.sqrt(info['mass']))
    t0=time.perf_counter()
    x,C,p=all_mps.solve(alpha,edges,80)
    q=f.decode(rd.join(x,C));info.update(ms80=1e3*(time.perf_counter()-t0),bound80=all_mps.hellinger_bound(p))
    res['mps80']=float(np.sqrt(max(0.,1-np.sqrt(q)@w)))
    res['same_singles']=float(np.sqrt(max(0.,1-np.sqrt(f.independent(x))@w)))
    info['density_bound']=contraction*info['bound80']
    assert abs(res['mps80']-res['mps48'])<contraction*(info['bound48']+info['bound80'])+1e-11
    return dict(r,res=res,info=info)
def report(rows):
    for name in ['joint','bend','sign12']:
        w=[r for r in rows if r['case']==name]
        print(name,len(w))
        for k in ['mps80','mps48','same_singles','deph','matched','prod','dual','quad']:
            print(k,average(w,k),comp(w,'mps80',k))
        for k in ('ms80','bound80','density_bound'):
            a=[r['info'][k] for r in w];print(k,np.mean(a),np.median(a),max(a))
if __name__=='__main__':
    if '--read' in sys.argv:report(study.read('refined.json'));sys.exit()
    with ProcessPoolExecutor(5) as pool:rows=list(pool.map(job,study.read('wide_read.json')))
    report(rows)
    if '--save' in sys.argv:Path('refined.json').write_text(json.dumps(rows))
    else:
        for r,s in zip(rows,study.read('refined.json'),strict=True):assert r['seed']==s['seed'] and abs(r['res']['mps80']-s['res']['mps80'])<1.e-8
