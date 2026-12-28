"""Fresh, matched comparison after diagnosing saturation in the original selected sites."""
from tri_study import *
from tri import product as closure
import tri_rank as tr
from tri_time import median
def fresh():
    for r in records('test'):
        if not r['case'].startswith('sign'):yield dict(r,seed=r['seed']+12873146371199,part='follow')
def rules(n):
    a=fitted(n);r=replace(a,movable=True)
    return dict(original=a,move=r,one=replace(r,R=1),zero=replace(r,lam=0.),pair=replace(r,phase='f'),
        ideal=replace(r,kind='ideal'),product=replace(r,kind='product'),deph=replace(r,kind='deph'),
        mix=replace(r,kind='mix'),cut=replace(r,kind='cut'),bare=replace(r,kind='bare'),
        direct=replace(r,kind='direct'),classical=fitted(n,'mix'),local=fitted(n,'local'),power=fitted(n,'power'))
def trial(row):
    g,X,W=ds.data(row);w=W.mean(0);s=source(g,X);res={};diag={}
    for k,r in rules(len(X)).items():
        z=score(s,r,S,seed(row));q=decode(s,r,z);res[k]=H(q,w)
        if k in ['move','original']:
            y=features(s,r.tau)['f'];ids=sites(s,r);a=cap(y,r.base,r.gain)[0];b=cap(z,r.base,r.gain)[0]
            f,p,j=inputs(s,r);v=tr.kron_many(tr.local(f,p));U=tr.unitary(r.g,r.d)
            for _ in range(r.R):v=tr.advance(v,U,15)
            t=tr.compression(v,15);zz=tr.signs(abs(v)**2)
            diag[k]=dict(rank=t['rank999'],full=float((a[ids]>=1-1.e-12).mean()),gain=float(np.abs(a[ids]-b[ids]).mean()),
                         Hshift=float(np.linalg.norm(np.sqrt(q)-np.sqrt(decode(s,r,y)))/np.sqrt(2)),
                         closure=tr.rms(zz-closure(f,p,r)),shot=float(np.sqrt(np.mean(1-zz*zz)/S)))
    return dict(row,res=res,diag=diag)
def report_f(w):
    print('total',len(w))
    for k in w[0]['res']:print(k,mean(w,k),interval(w,'move',k),*[mean([x for x in w if x['n']==n],k) for n in ds.SIZES])
    for n in [None,*ds.SIZES]:
        for k in ['original','move']:
            u=[x['diag'][k] for x in w if n is None or x['n']==n]
            print(n,k,{key:float((np.median if key=='rank' else np.mean)([a[key] for a in u])) for key in u[0]},'same',sum(v['Hshift']<1.e-12 for v in u))
def time_rows(w):
    out=[];seen=set()
    for row in w:
        if (row['case'],row['n']) in seen:continue
        seen.add((row['case'],row['n']));g,X,W=ds.data(row);a=rules(len(X));rng=np.random.default_rng(seed(row))
        Q=rng.random((1024,g.d));tm={}
        for name in rng.permutation(['move','one','original','zero','product','deph','mix','local','classical']):
            r=a[name];tm[name]=[]
            for j in range(4):
                t=time.perf_counter_ns();q=fit(g,X,r,S,seed(row));d=model.query(g,q,Q);val=(time.perf_counter_ns()-t)*1.e-6
                if j:tm[name].append(val)
                else:assert abs(H(q,W.mean(0))-row['res'][name])<1.e-9 and np.isfinite(d).all()
        out.append(dict(seed=row['seed'],times=tm))
    return out
if __name__=='__main__':
    save='--save' in sys.argv
    if '--read' in sys.argv or '--time' in sys.argv:w=read('follow')
    else:
        with ProcessPoolExecutor(int(os.environ.get('TRI_WORKERS','12'))) as pool:w=list(pool.map(trial,fresh()))
        seeds={r['seed'] for r in w}
        assert len(seeds)==len(w)==240 and not seeds&{r['seed'] for ph in ['dev','test','repeat'] for r in records(ph)}
        if save:Path('tri_follow.json').write_text(json.dumps(w))
        else:
            from tri_scan import compare
            compare(w,read('follow'))
    if '--time' in sys.argv:
        out=time_rows(w)
        if save:Path('tri_follow_time.json').write_text(json.dumps(out))
    elif Path('tri_follow_time.json').exists():out=read('follow_time')
    else:out=[]
    report_f(w)
    if out:print('times',{k:median(out,k) for k in out[0]['times']})
