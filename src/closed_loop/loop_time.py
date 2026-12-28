"""Wall times on 30 held-out data sets, including every label and all density queries."""
import os
for k in ('MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','BLIS_NUM_THREADS','OMP_NUM_THREADS'):os.environ[k]='1'
from loop_study import *
import platform
from loop_deep import deep_rules
standard=['hist','pilot','spectral','balanced_pilot','balanced_spectral']
def once(grid,X,points,key,s,l,seed):
    if key=='hist':q=grid.counts(X)/len(X)
    elif key in standard:
        q=model.pilot(grid,X)[1] if key.endswith('pilot') else droplet.spectral(grid,X)
        if key.startswith('balanced'):q=repair(grid,q,grid.counts(X)/len(X))
    else:q=fit(grid,X,s,l,B,seed)
    return q,model.query(grid,q,points)
def measure(r,db):
    grid,X,W=ds.data(r)
    rng=np.random.default_rng(r['seed']+567175)
    points=rng.random((1024,grid.d))
    extra=deep_rules(db['policy'],r['n'],r['d'])
    keys=standard+['deep','deph']+['coh2','coh4','deph2','deph4','mid4','cut4','swap2','swap4','shuffle8','same_cut4','same_deph4','same_mid4','same_open4']
    times={}
    for key in rng.permutation(keys):
        s,l=extra[key] if key in extra else (None,0.) if key in standard else fitted(len(X),key)
        samples=[]
        for t0 in range(4):
            st=time.perf_counter_ns();q,v=once(grid,X,points,key,s,l,r['seed'])
            ms=(time.perf_counter_ns()-st)*1e-6
            if t0:samples.append(ms)
            else:
                assert len(v)==1024 and np.isfinite(v).all() and abs(q.sum()-1)<1e-10
                assert abs(score(q,W.mean(0))-r['res'][key])<1e-9,(key,r['seed'])
        times[key]=samples
    return dict(case=r['case'],seed=r['seed'],n=r['n'],times=times)
def median(rows,k):return float(np.median([np.median(r['times'][k]) for r in rows]))
def show(db):
    print(db['machine']);w=db['rows']
    assert len(w)==30
    for key in sorted(w[0]['times']):
        print(key,'%.6f'%median(w,key),*[round(median([r for r in w if r['n']==n],key),5) for n in ds.SIZES])
def main():
    out=[];st=time.time();seen=defaultdict(int)
    deep=json.loads(Path('loop_deep.json').read_text())
    results={r['seed']:r['res'] for r in deep['rows']}
    for r in json.loads(Path('loop_test.json').read_text()):
        k=r['case'],r['n']
        if k[0].startswith('sign') or seen[k]>=2:continue
        r['res'].update(results[r['seed']]);seen[k]+=1;out.append(measure(r,deep))
        if len(out)%3==0:print('timed',len(out),round(time.time()-st,2),flush=True)
    return dict(machine=[platform.platform(),platform.python_version(),np.__version__],rows=out)
if __name__=='__main__':
    f=Path('loop_time.json')
    db=json.loads(f.read_text()) if '--read' in sys.argv else main();show(db)
    if '--save' in sys.argv:f.write_text(json.dumps(db))
