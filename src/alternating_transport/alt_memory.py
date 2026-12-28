"""Matched continuing-column dephasing on the initial 60 eight-row cases."""
from alt_wide import *
def evaluate_cut(r):
    grid,X,ids,p,w=prep(r)
    s,l=fitted(r['n'],'transfer8')
    assert s.mode=='pi'
    rows=data(ids,r,False)
    out=freq(grid,replace(s,mode='cut'),rows,r['seed']+1390259)/B
    return dict(seed=r['seed'],value=float(score(blend(p,out,l),w)))
def report(results):
    rows=json.loads(Path('alt_wide.json').read_text())
    for x,y in zip(rows,results,strict=True):
        assert x['seed']==y['seed']
        x['res']['cut8']=y['value']
    for n in (0,*ds.SIZES):
        w=[r for r in rows if not n or r['n']==n]
        print(n,avg(w,'transfer8'),avg(w,'cut8'),interval(w,'transfer8','cut8'))
if __name__=='__main__':
    path=Path('alt_memory.json');start=time.time()
    if '--read' in sys.argv:report(json.loads(path.read_text()))
    else:
        result=[]
        with ProcessPoolExecutor(int(os.environ.get('ALT_WORKERS','15'))) as pool:
            for j,r in enumerate(pool.map(evaluate_cut,subset())):
                result.append(r)
                if (j+1)%10==0:print(j+1,round(time.time()-start,3),flush=True)
        if '--save' in sys.argv:path.write_text(json.dumps(result))
        else:
            for x,y in zip(result,json.loads(path.read_text()),strict=True):assert x['seed']==y['seed'] and abs(x['value']-y['value'])<1e-8
        report(result)
