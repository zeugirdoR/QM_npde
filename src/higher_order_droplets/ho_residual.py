"""Keep the even law exact. Replace only the odd response by its leading term."""
from ho_test import *
def job_odd(row):
    g,X,W,folds=ds.data(row);w=W.mean(0)
    qt=[];qe=[];negt=[];nege=[]
    t=config()['echo'];z=config()['tri_gap']
    for v in folds:
        C=il.Joint(hm.history(v,il.P))
        ep=run(C,echo(t));en=run(C,echo(-t));ee=(ep+en)/2
        tp1,tn=tri_laws(C,z);te=(tp1+tn)/2
        e0=ee+t**3*echo_poly(C,3)[1];u0=te+z**3*tri_poly(C)[2]
        negt.append(-np.minimum(u0,0.).sum());nege.append(-np.minimum(e0,0.).sum())
        qt.append([tp1,te,positive(u0)])
        qe.append([ep,ee,positive(e0)])
    qt=np.array(qt);qe=np.array(qe);res={}
    risk=lambda p:float(np.mean(np.sqrt(np.maximum(0.,1.-np.sqrt(p)@w))))
    diag={}
    for k,laws in [('echo',qe),('contrast',qt)]:
        a,b,c=laws.mean(0)
        res[k]=risk(a);res[k+'_neutral']=risk(b);res[k+'_hybrid']=risk(c)
        diag[k]=[H(a,b),H(a,c)]
        assert abs(res[k]-row['res'][k])<1e-9
    if row['part']=='main':
        rng=np.random.default_rng(row['seed']+224191)
        for j,k in [(0,'contrast'),(1,'contrast_neutral')]:
            for n in SHOTS:
                est=sum(rng.multinomial(n//len(folds),u[j],size=5) for u in qt)/n
                res[k+str(n)]=risk(est)
    return dict(case=row['case'],seed=row['seed'],n=row['n'],part=row['part'],res=res,diag=diag,negative=dict(contrast=float(np.mean(negt)),echo=float(np.mean(nege))))
def results(rows):
    for name in ['main','repeat']:
        for stress in [False,True]:
            w=[x for x in rows if x['part']==name and x['case'].startswith('sign')==stress]
            for k in ['echo','contrast']:
                print(name,stress,k,'hybrid',average(w,k+'_hybrid'),'exact minus hybrid',comp(w,k,k+'_hybrid'),'neutral & hybrid distance',np.mean([r['diag'][k] for r in w],axis=0),'clipped',np.mean([r['negative'][k] for r in w]))
            if name=='main':
                for n in SHOTS:
                    a='contrast'+str(n);b='contrast_neutral'+str(n)
                    print('shots',n,average(w,a),average(w,b),study.interval(w,a,b))
if __name__=='__main__':
    path='ho_residual.json'
    if '--read' in sys.argv:results(study.read(path));sys.exit()
    data=study.read('ho_main.json')+study.read('ho_repeat.json')
    with ProcessPoolExecutor(10) as pool:rows=list(pool.map(job_odd,data,chunksize=3))
    results(rows)
    if '--save' in sys.argv:Path(path).write_text(json.dumps(rows,separators=(',',':')))
    else:
        for x,y in zip(rows,study.read(path),strict=True):assert max(abs(v-y['res'][k]) for k,v in x['res'].items())<1e-9
