"""New 4-bit study. Policies transferred directly from the primary 12-bit fits."""
from flow_study import *
def smaller():
    for r in ds.jobs('main',True):
        if r['case'] in ('chain','mixture','bend'):
            yield dict(r,b=1,seed=r['seed']+78620340677996,part='small')
def rules(n):
    a=fitted(n,'butterfly')
    return dict(dense=replace(a,kind='coh'),matched=replace(a,kind='deph'),deph=replace(fitted(n,'butterfly_mix'),kind='deph'),
                means=a,mix=fitted(n,'butterfly_mix'),local=fitted(n,'local'),agreement=fitted(n,'agreement'))
def trial(row):
    g,X,W=ds.data(row);w=W.mean(0);s=source(g,X);ans={}
    for k,r in rules(len(X)).items():
        x=angles(s,r)
        if k=='dense':
            z,words=run(x,r,S,seed(row),True)
            assert abs(read_words(words)-z).max()<1.e-12
        else:z=score(x,r,S,seed(row))
        ans[k]=H(decode(s,r,z),w)
    return dict(row,res=ans)
def timing(rows):
    times=[];seen=set()
    for row in rows:
        key=row['n'],row['case']
        if key in seen:continue
        seen.add(key)
        g,X,W=ds.data(row);rng=np.random.default_rng(row['seed']+5353)
        points=rng.random((1024,g.d));a=rules(len(X));tm={}
        for k in rng.permutation(list(a)):
            r=a[k];tm[k]=[]
            for j in range(4):
                start=time.perf_counter_ns();q=fit(g,X,r,S,seed(row));values=model.query(g,q,points)
                elapsed=(time.perf_counter_ns()-start)*1e-6
                if j:tm[k].append(elapsed)
                else:assert abs(H(q,W.mean(0))-row['res'][k])<1.e-9 and np.isfinite(values).all()
        times.append(dict(seed=row['seed'],times=tm))
    return times
def report_small(w,tm):
    print(len(w),len(tm))
    for k in w[0]['res']:
        print(k,mean(w,k),interval(w,'dense',k),np.median([np.median(t['times'][k]) for t in tm]) if tm else None)
if __name__=='__main__':
    mode='--save' in sys.argv
    if '--time' in sys.argv or '--read' in sys.argv:w=read('small')
    else:
        with ProcessPoolExecutor(int(os.environ.get('FLOW_WORKERS','11'))) as pool:w=list(pool.map(trial,smaller()))
        assert len(w)==144 and len(set(v['seed'] for v in w))==144
        if mode:Path('flow_small.json').write_text(json.dumps(w))
        else:
            for a,b in zip(w,read('small'),strict=True):
                assert a['seed']==b['seed'] and max(abs(v-b['res'][k]) for k,v in a['res'].items())<1.e-8
    if '--time' in sys.argv:
        tm=timing(w)
        if mode:Path('flow_small_time.json').write_text(json.dumps(tm))
    else:tm=read('small_time') if Path('flow_small_time.json').exists() else []
    report_small(w,tm)
