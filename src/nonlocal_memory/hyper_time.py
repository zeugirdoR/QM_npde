import os
for k in ['OPENBLAS_NUM_THREADS','BLIS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='1'
from hyper_study import *
import platform
def timed(w,p):
    g,X,W=ds.data(w);rng=np.random.default_rng(w['seed']+18227)
    points=rng.random((1024,g.d));times={}
    for key in rng.permutation(['coh','deph','hub','ideal','random','quartic','pair','self','spectral','pilot','only_coh','same_ideal','hist']):
        r=None if key in ['pilot','spectral','hist'] else Rule(**p[key])
        a=[]
        for j in range(4):
            start=time.perf_counter_ns()
            if key=='pilot':q=model.pilot(g,X)[1]
            elif key=='spectral':q=droplet.spectral(g,X)
            elif key=='hist':q=g.counts(X)/len(X)
            else:q=fit(g,X,r,S,seed(w))
            values=model.query(g,q,points)
            elapsed=(time.perf_counter_ns()-start)/1.e6
            if j:a.append(elapsed)
            else:
                assert np.isfinite(values).all() and abs(H(q,W.mean(0))-w['res'][key])<1e-9
        times[key]=a
    return dict(seed=w['seed'],case=w['case'],n=w['n'],times=times)
def median(w,k):return float(np.median([np.median(r['times'][k]) for r in w]))
def collect():
    meta=[platform.platform(),platform.python_version(),np.__version__];p=read('policy')
    runs=[]
    for phase in ['test','repeat']:
        seen=set()
        for r in get(phase):
            key=r['case'],r['n']
            if key in seen:continue
            seen.add(key);runs.append(timed(r,p[str(r['n'])]))
    assert len(runs)==30
    return dict(env=meta,rows=runs)
if __name__=='__main__':
    data=read('time') if '--read' in sys.argv else collect()
    if '--save' in sys.argv:Path('hyper_time.json').write_text(json.dumps(data))
    rows=data['rows']
    print(data['env'])
    for key in sorted(rows[0]['times']):
        print(key,median(rows,key),*[median([v for v in rows if v['n']==n],key) for n in ds.SIZES])
