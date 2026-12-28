"""Wall time including scheduling, ideal sampling, histogram and 1024 density queries."""
import os
for k in ('MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','BLIS_NUM_THREADS','OMP_NUM_THREADS'):os.environ[k]='1'
from alt_study import *
import platform
def once(grid,X,points,key,s,l,seed,iid):
    if key=='hist':q=grid.counts(X)/len(X)
    elif key=='pilot':q=model.pilot(grid,X)[1]
    elif key=='spectral':q=droplet.spectral(grid,X)
    else:q=fit(grid,X,s,l,B,seed,iid)
    return q,model.query(grid,q,points)
def measure(r):
    iid=r['iid'];grid,X,W=ds.data(r)
    rng=np.random.default_rng(r['seed']+567175)
    points=rng.random((1024,grid.d))
    keys=['hist','pilot','spectral','coh2','coh4','row4','deph2','deph4','same_mid4','same_deph4','same_cut4','same_none4','pair','perm','walk','coh_best','deph_best','row_best']
    times={}
    for key in rng.permutation(keys):
        s,l=(None,0.) if key in ['hist','pilot','spectral'] else fitted(len(X),key,iid)
        samples=[]
        for t0 in range(4):
            st=time.perf_counter_ns();q,v=once(grid,X,points,key,s,l,r['seed'],iid)
            ms=(time.perf_counter_ns()-st)*1e-6
            if t0:samples.append(ms)
            else:
                assert len(v)==1024 and np.isfinite(v).all() and abs(q.sum()-1)<1e-10
                assert abs(score(q,W.mean(0))-r['res'][key])<1e-9,(key,r['seed'])
        times[key]=samples
    return dict(case=r['case'],seed=r['seed'],n=r['n'],iid=iid,times=times)
def median(rows,k):return float(np.median([np.median(r['times'][k]) for r in rows]))
def show(db):
    print(db['machine'])
    for iid in [False]:
        w=[r for r in db['rows'] if r['iid']==iid]
        for key in sorted(w[0]['times']):
            print('iid' if iid else 'balanced',key,'%.6f'%median(w,key),*[round(median([r for r in w if r['n']==n],key),5) for n in ds.SIZES])
def main():
    out=[];st=time.time()
    for part in ('balanced',):
        rows=json.loads(Path('alt_study.json').read_text())['rows']
        seen=defaultdict(int)
        for r in rows:
            k=r['case'],r['n']
            if k[0].startswith('sign') or seen[k]>=(2 if part=='balanced' else 1):continue
            seen[k]+=1
            out.append(measure(r))
            if len(out)%3==0:print('timed',len(out),round(time.time()-st,2),flush=True)
    return dict(machine=[platform.platform(),platform.python_version(),np.__version__],rows=out)
if __name__=='__main__':
    f=Path('alt_time.json')
    db=json.loads(f.read_text()) if '--read' in sys.argv else main();show(db)
    if '--save' in sys.argv:f.write_text(json.dumps(db))
