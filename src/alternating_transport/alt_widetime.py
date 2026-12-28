"""Width stress timing. One pass per method per stratum, after a separate warm-up."""
from alt_time import *
def main():
    c=json.loads(Path('alt_confirm.json').read_text())
    d={q['seed']:q['deph8'] for q in c['rows']}
    times=[];seen=set()
    for r in json.loads(Path('alt_wide.json').read_text()):
        n=r['n'];k=(r['case'],n)
        if k in seen:continue
        seen.add(k);grid,X,W=ds.data(r)
        rng=np.random.default_rng(r['seed']+567175)
        points=rng.random((1024,grid.d))
        _,s,l=c['policy'][str(n)]
        a={'transfer8':fitted(n,'transfer8'),'deph8':(Rule(**s),l),'coh4':fitted(n,'coh4'),'pilot':(None,0.),'spectral':(None,0.)}
        r['res']['deph8']=d[r['seed']]
        if not times:
            for key,(rule,w) in a.items():once(grid,X,points,key,rule,w,r['seed'],False)
        vals={}
        for key in rng.permutation(list(a)):
            rule,w=a[key];start=time.perf_counter_ns()
            q,v=once(grid,X,points,key,rule,w,r['seed'],False)
            vals[key]=[(time.perf_counter_ns()-start)*1.e-6]
            assert abs(score(q,W.mean(0))-r['res'][key])<1e-9
        times.append(dict(n=n,seed=r['seed'],case=r['case'],times=vals))
        print(k,vals['transfer8'],flush=True)
    return times
if __name__=='__main__':
    f=Path('alt_widetime.json')
    t=json.loads(f.read_text()) if '--read' in sys.argv else main()
    if '--save' in sys.argv:f.write_text(json.dumps(t))
    assert len(t)==15
    for key in t[0]['times']:print(key,median(t,key))
