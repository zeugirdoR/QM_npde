"""Same angle-pair search for coherent, parity-dephased and fully pinched propagation."""
import sys,json,numpy as np,study,time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import il_data as ds, interleaved as il, memory as hm
AXIS=(0.,.00025,.0005,.001,.0015,.002,.003,.004,.006,.015,.04,.12,.35)
GRID=[(a,b,2) for a in (0.,*AXIS[1:],*[-x for x in AXIS[1:]]) for b in (0.,*AXIS[1:],*[-x for x in AXIS[1:]])]
NONNEG=[p for p in GRID if min(p[:2])>=0.]
def tune(row):
    g,X,W,folds=ds.data(row);truth=W.mean(0)
    z=np.zeros((len(GRID),g.M));d=np.zeros((len(NONNEG),g.M))
    for v in folds:
        C=il.Joint(hm.history(v,il.P))
        for i,p in enumerate(GRID):z[i]+=C.out(*p,raw=True)/len(folds)
        for i,p in enumerate(NONNEG):d[i]+=C.out(*p,prob=True,raw=True)/len(folds)
    av=np.array([np.mean([z[GRID.index((sa*a,sb*b,c))] for sa in [-1,1] for sb in [-1,1]],axis=0) for a,b,c in NONNEG])
    def risk(q):
        assert np.max(abs(q.sum(1)-1))<1e-10 and q.min()>=0
        return np.sqrt(np.maximum(0.,1.-np.sqrt(q)@truth))
    return risk(z),risk(av),risk(d)
def choose(db):
    out={}
    for tag,base in [('free','net'),('net','net'),('aligned','net'),('shifted','net'),('even','even'),('pop','pop')]:
        grid=GRID if base=='net' else NONNEG
        masks={'net':lambda a,b: a*b!=0,'aligned':lambda a,b:b==0,'shifted':lambda a,b:a==0}
        include=masks.get(tag,lambda a,b:True)
        v=db[base].mean(0)
        ix=min([j for j,(a,b,c) in enumerate(grid) if include(a,b)],key=lambda j:v[j])
        print(tag,grid[ix],v[ix],'off',v[0],flush=True)
        out[tag]=list(grid[ix])
    return out
if __name__=='__main__':
    rows=study.read('development.json')[::6];assert len(rows)==96
    if '--read' in sys.argv:db=np.load('il_dev.npz')
    else:
        start=time.perf_counter();results=[]
        with ProcessPoolExecutor(10) as pool:
            for r in pool.map(tune,rows,chunksize=1):
                results.append(r)
                if len(results)%16==0:print(len(results),'time',round(time.perf_counter()-start,1),flush=True)
        db={k:np.stack(a) for k,a in zip(['net','even','pop'],zip(*results))}
    cfg=choose(db)
    if '--save' in sys.argv:
        Path('il_policy.json').write_text(json.dumps(cfg,indent=2));np.savez_compressed('il_dev.npz',**db)
    else:
        assert cfg==study.read('il_policy.json')
        for k in db:np.testing.assert_allclose(db[k],np.load('il_dev.npz')[k],atol=1e-9,rtol=0)
