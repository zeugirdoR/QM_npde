"""Wall-clock benchmark. Explicit density fit and 1,024 queries, no hardware included."""
import os
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','BLIS_NUM_THREADS'):os.environ[k]='1'
from dg_test import *
import platform
def bench(r):
    g,X,w=data(r);rng=np.random.default_rng(r['seed']+731)
    Q=rng.random((1024,g.d));hid='a' in r
    names=['chain','dephased','direct','degree3','degree5','any','refit','pilot','uniform' if hid else 'spectral']
    ms={k:[] for k in names}
    def compute(k):
        if k=='refit':
            ids=g.labels(X);mask=discover(g,ids,'any')
            c=character(g,mask);q=law(stratify(None if hid else pilot(g,X),c),c,score(g,ids,mask))
        else:
            method={'degree3':3,'degree5':5}.get(k,k)
            q=infer(g,X,kind=method,conditional=not hid)
        return model.query(g,q,Q),q
    for trial in range(8):
        for k in rng.permutation(names):
            t0=time.perf_counter_ns()
            out,q=compute(k)
            elapsed=(time.perf_counter_ns()-t0)/1.e6
            if trial:ms[k].append(elapsed)
            else:
                assert len(out)==1024 and np.isfinite(out).all()
                assert abs(risk(q,w)-r['res'][k])<1e-10,k
    return dict(case=r['case'],n=r['n'],d=r['d'],seed=r['seed'],ms=ms)
def describe(db):
    print('Platform',db['machine'],'ms for one fit plus 1024 density queries')
    for tag in ['hidden','ordinary','sign']+['hidden'+str(x) for x in (6,9,12,15)]:
        rows=[r for r in db['rows'] if (r['case'].startswith(tag) if tag!='ordinary' else not r['case'].startswith(('hidden','sign')))]
        print(tag,len(rows),'median of dataset medians, paired ratio to chain')
        ref=np.array([np.median(x['ms']['chain']) for x in rows])
        for k in rows[0]['ms']:
            a=np.array([np.median(x['ms'][k]) for x in rows])
            print(k,'%.6f %.5f'%(np.median(a),np.median(a/ref)))
if __name__=='__main__':
    path=Path('dg_time.json')
    if '--read' in sys.argv:describe(json.loads(path.read_text()));sys.exit()
    db=json.loads(Path('dg_results.json').read_text());rows=[];seen={}
    for r in db:
        key=(r['case'],r['n'],r.get('a'))
        if r['part']!='main' or seen.get(key,0)>=3:continue
        seen[key]=seen.get(key,0)+1
        rows.append(bench(r))
        if len(rows)%12==0:print('timed',len(rows),flush=True)
    out=dict(machine=[platform.platform(),platform.python_version(),np.__version__],rows=rows)
    describe(out)
    if '--save' in sys.argv:path.write_text(json.dumps(out))
