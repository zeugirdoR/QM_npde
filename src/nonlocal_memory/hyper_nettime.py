"""Single-process timed connected fits including 1,024 queries, and a size sweep."""
import os
for k in ['OPENBLAS_NUM_THREADS','BLIS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='1'
from hyper_connected import *
from hyper_time import median
def selected():
    seen=set()
    for ph in ['test','repeat']:
        for r in get(ph):
            k=(ph,r['case'],r['n'])
            if k not in seen:seen.add(k);yield r
def one_fit(g,X,w,sd,r,method,points):
    rng=np.random.default_rng(sd+797304391);T=time.perf_counter_ns()
    if method=='pilot':q=model.pilot(g,X)[1]
    elif method in ['self','pair']:q=fit(g,X,r)
    else:
        src=source(g,X);x=angles(src,r).reshape(-1,4);m=len(x)
        if method in ['fixed','scaled','ideal']:
            eta=r.eta if method!='scaled' else r.eta*np.sqrt(3/m)
            z=global_means(x,r.phi,eta)
        elif method=='coh':
            graphs=[Graph(x,4,r.phi,r.eta,i) for i in range(8)]
            z=sum((-1)**(1+(i%8).bit_count())*overlap(graphs[i%8].draw(rng)) for i in range(S))/S
        else:z=sum((-1)**(1+(i%8).bit_count())*overlap(rng.integers(0,2,size=4*m)) for i in range(S))/S
        q=decode(src,r,z.reshape(-1,3))
    values=model.query(g,q,points)
    dt=(time.perf_counter_ns()-T)/1e6
    assert np.isfinite(values).all()
    return dt,H(q,w)
def benchmark():
    out={}
    for size in ['large','small']:
        rows=[]
        if size=='large':
            index={r['seed']:r for r in read('global')}
            jobs=[(*ds.data(r)[:2],ds.data(r)[2].mean(0),r['seed'],index[r['seed']]) for r in selected()]
            keys=['fixed','scaled','pilot']
        else:
            index={r['seed']:r for r in read('connected')}
            jobs=[]
            for c,n,j in product([0,1],[256,4096],range(2)):
                args=data(c,n,j);jobs.append((*args,index[args[-1]]))
            keys=['coh','deph','ideal','self','pair','pilot']
        for g,X,w,sd,ref in jobs:
            rng=np.random.default_rng(sd+5891);points=rng.random((1024,g.d));ts={}
            for method in rng.permutation(keys):
                rule=fitted(len(X),method if method in ('self','pair') else 'coh')
                v=[]
                for rep in range(4):
                    dt,h=one_fit(g,X,w,sd,rule,method,points)
                    if method!='deph':assert abs(h-ref['res'][method])<1e-9
                    if rep:v.append(dt)
                ts[method]=v
            rows.append(dict(seed=sd,times=ts))
        out[size]=rows
    return out
def size_sweep():
    rows=[]
    for row in selected():
        g,X,_=ds.data(row);r=fitted(row['n'])
        x=angles(source(g,X),r).reshape(-1,4)
        x=np.random.default_rng(row['seed']+87292).permutation(x)
        for m in [3,7,15,31,63,127,255,511,1023,2047,4095]:
            z=x[:m]
            rows.append(dict(seed=row['seed'],m=m,bound=float(np.exp(bound(z,r.eta))),
                fixed=float(np.sqrt(np.mean(global_means(z,r.phi,r.eta)**2))),
                scaled=float(np.sqrt(np.mean(global_means(z,r.phi,r.eta*np.sqrt(3/m))**2)))))
    return rows
if __name__=='__main__':
    db=read('nettime') if '--read' in sys.argv else dict(bench=benchmark(),sweep=size_sweep())
    if '--save' in sys.argv:Path('hyper_nettime.json').write_text(json.dumps(db))
    for k,rows in db['bench'].items():print(k,[(j,median(rows,j)) for j in rows[0]['times']])
    for m in sorted(set(r['m'] for r in db['sweep'])):
        print(m,*[np.median([r[k] for r in db['sweep'] if r['m']==m]) for k in ('fixed','scaled','bound')])
