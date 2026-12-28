"""Calibration refinement on the same historical observations, before the test."""
import tune,rewrite as r,truth,study as sc,numpy as np,time,sys,json
from itertools import product
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
def options(k):
    if k=='shrink':return list(product(np.arange(4,13)/16,repeat=2))
    if k=='independent':return list(product(np.arange(4,11)/10,np.arange(-6,9)/10))
    if k=='dephased':return list(product(np.arange(3,13)/10,repeat=2))
    # A sign change of both B factors in the shortest three-write return cancels.
    return list(product([-.9,-.7,-.5,.4,.5,.6,.7,.8,.9,1.],[-.9,-.7,-.5,.3,.4,.5,.6,.7,.8,.9,1.]))
def job(task):
    i,half=task
    name,d,b=truth.CASES[i];g=r.Grid(d,b)
    w=np.load('weights_'+name+'.npy').mean(0)
    seeds=[z for z in sc.read('development.json') if z['case']==name][::6][half::2]
    scores={k:[] for k in tune.METHODS}
    for z in seeds:
        f=r.learn(truth.data(name,g,z['n'],z['seed']),b)
        table=r.reflect(g,f.s,f.specs(1,1))
        for k in tune.METHODS:
            vals=[]
            for u,v in options(k):
                a,beta=u/np.sqrt(d),v/np.sqrt(d)
                if k=='dephased':q=r.combine(table,a,beta)
                elif k=='shrink':q=r.shrink(g,f.s,f.specs(u/d,v/d))
                else:q=f.exact(a,beta,axis='interact' if k=='coherent' else 'local')
                vals.append(float(np.sqrt(max(0,1-w@np.sqrt(q)))))
            scores[k].append(vals)
    return scores
def report(data):
    config={}
    for k in tune.METHODS:
        co=tune.SH if k=='shrink' else tune.GRID
        z=sorted(zip(data[k].mean(0),options(k)))+list(zip(np.load('coarse.npy').mean(0)[:,tune.METHODS.index(k)],co))
        z=sorted(z);print(k,z[:5]);config[k]=list(z[0][1])
    return config
if __name__=='__main__':
    if '--read' in sys.argv:report(np.load('refined.npz'));sys.exit()
    tic=time.perf_counter()
    with ProcessPoolExecutor(max_workers=12) as pool:
        tasks=list(product(range(6),range(2)))
        scores=list(pool.map(job,tasks))
    data={k:np.vstack([z[k] for z in scores]) for k in tune.METHODS}
    print('Sec',time.perf_counter()-tic)
    config=report(data)
    if '--save' in sys.argv:
        np.savez('refined.npz',**data);Path('choice.json').write_text(json.dumps(config,indent=1))
    else:
        assert config==sc.read('choice.json')
        for k in data:np.testing.assert_allclose(data[k],np.load('refined.npz')[k],rtol=0,atol=1e-9)
