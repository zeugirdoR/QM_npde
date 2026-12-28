"""Paired end-to-end CPU timings with independent preprocessing for each estimator."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','BLIS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
from twin_summary import *
import platform
def once(grid,X,k,s,points,sd):
    if k=='hist':q=grid.counts(X)/len(X)
    elif k=='pilot':q=model.pilot(grid,X)[1]
    elif k=='spectral':q=droplet.spectral(grid,X)
    elif k.endswith('analytic'):
        src=encode(grid,X);q=decode(src,s,dephased_means(src,s))
    else:q=fit(grid,X,s,0 if k.startswith('exact') else SHOTS,sd)
    return q,model.query(grid,q,points)
def measure(r,pol):
    grid,X,W=ds.data(r);rng=np.random.default_rng(r['seed']+64167)
    points=rng.random((1024,grid.d))
    keys=['pilot','spectral','hist','coh','local','linear','deph','cut','bridge','blend_coh','blend_local','blend_deph']
    if pol is None:keys+=['exact_coh','no_mix','same_deph','same_cut','same_bridge','long','long_deph','wide8','one','contrast']
    else:keys.remove('hist');keys+=['analytic','blend_analytic','signed_coh','signed_deph']
    times={}
    for key in rng.permutation(keys):
        s=None
        if key not in ('hist','pilot','spectral'):
            s=fitted(len(X),key.removeprefix('exact_')) if pol is None else Rule(**pol[key])
        sample=[]
        for j in range(4):
            t=time.perf_counter_ns();q,v=once(grid,X,key,s,points,seed(r));ms=(time.perf_counter_ns()-t)/1e6
            if j:sample.append(ms)
            else:
                assert len(v)==1024 and np.isfinite(v).all() and abs(q.sum()-1)<1e-10
                assert abs(score(q,W.mean(0))-r['res'][key])<1e-9,(key,r['seed'])
        times[key]=sample
    return dict(case=r['case'],n=r['n'],seed=r['seed'],times=times)
def median(w,key):return float(np.median([np.median(r['times'][key]) for r in w]))
def show(db):
    print(db['machine'])
    for k in ('main','follow'):
        w=db[k];assert len(w)==30
        for key in sorted(w[0]['times']):
            print(k,key,round(median(w,key),6),*[round(median([r for r in w if r['n']==n],key),5) for n in ds.SIZES])
def main():
    db=dict(machine=[platform.platform(),platform.python_version(),np.__version__]);st=time.time()
    rep=read('follow')
    for name,w in [('main',rows()),('follow',rep['rows'])]:
        out=[];seen=defaultdict(int)
        for r in w:
            k=r['case'],r['n']
            if seen[k]>=2:continue
            seen[k]+=1;out.append(measure(r,None if name=='main' else rep['policy'][str(r['n'])]))
            if len(out)%5==0:print('timed',name,len(out),round(time.time()-st,2),flush=True)
        db[name]=out
    return db
if __name__=='__main__':
    db=read('time') if '--read' in sys.argv else main();show(db)
    if '--save' in sys.argv:Path('twin_time.json').write_text(json.dumps(db))
