"""Measure from one raw dataset through a normalized density and 1024 point queries."""
import os
for k in ['MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','BLIS_NUM_THREADS','OMP_NUM_THREADS']:os.environ[k]='1'
from ip_jobs import *
import platform
BASE=['hist','pilot','spectral']
def once(g,X,Q,k,s,l,seed,cache):
    if k=='hist':q=g.counts(X)/len(X)
    elif k=='pilot':q=model.pilot(g,X)[1]
    elif k=='spectral':q=droplet.spectral(g,X)
    else:q=fit(g,X,s,l,k,65536,seed,cache)
    return q,model.query(g,q,Q)
def measure(r,fine):
    g,X,W=ds.data(r);rng=np.random.default_rng(r['seed']+2876);Q=rng.random((1024,g.d))
    keys=['multi','deph','matched','cross','walk','cut','local','single']+BASE
    out={}
    for k in rng.permutation(keys):
        s,l=parameters(g,len(X),k) if k not in BASE else (None,0.)
        cache=cumulative(table(g,s)) if not fine and k not in BASE+['local'] and l>0 else None
        tt={'direct':[],'lookup':[]}
        for h in range(4):
            for tag in (['direct','lookup'] if cache is not None else ['direct']):
                t0=time.perf_counter_ns()
                q,v=once(g,X,Q,k,s,l,r['seed'],cache if tag=='lookup' else None)
                ms=(time.perf_counter_ns()-t0)/1e6
                if h:tt[tag].append(ms)
                else:
                    assert np.isfinite(v).all() and len(v)==1024 and abs(q.sum()-1)<1e-10
                    if fine or k in BASE or tag=='lookup' or k=='local' or l==0:
                        target=r['res' if fine or k in BASE else 'shots'][k]
                        assert abs(score(q,W.mean(0))-target)<2e-9,(k,tag,score(q,W.mean(0)),target)
        out[k]=tt
    return dict(seed=r['seed'],case=r['case'],n=r['n'],fine=fine,times=out)
def med(rows,k,tag='direct'):
    return float(np.median([np.median(r['times'][k][tag]) for r in rows if r['times'][k][tag]]))
def show(db):
    print(db['machine'])
    for fine in [True,False]:
        rows=[r for r in db['rows'] if r['fine']==fine]
        print('fine',fine,len(rows))
        for k in sorted(rows[0]['times']):
            print(k,'%.6f'%med(rows,k),'%.6f'%med(rows,k,'lookup') if any(r['times'][k]['lookup'] for r in rows) else '-')
def run():
    out=[];start=time.time()
    for name in ['fine','compact']:
        fine=name=='fine'
        records=json.loads(Path('ip_'+name+'.json').read_text())
        if fine:records=records['rows']
        counts=defaultdict(int)
        for r in records:
            key=r['case'],r['n']
            if not r['case'].startswith('sign') and counts[key]<(2 if fine else 1):
                out.append(measure(r,fine));counts[key]+=1
                if len(out)%3==0:print('timed',len(out),round(time.time()-start,2),flush=True)
    return dict(machine=[platform.platform(),platform.python_version(),np.__version__],rows=out)
if __name__=='__main__':
    f=Path('ip_time.json')
    db=json.loads(f.read_text()) if '--read' in sys.argv else run()
    show(db)
    if '--save' in sys.argv:f.write_text(json.dumps(db))
