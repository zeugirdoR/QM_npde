import os
for k in ['OPENBLAS_NUM_THREADS','BLIS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='1'
from guard_connected import *
import platform
def timed(w,p):
    g,X,W=ds.data(w);rng=np.random.default_rng(w['seed']+18227)
    points=rng.random((1024,g.d));times={}
    for key in rng.permutation(['coh','deph','gaps','ideal','bare','formula','four','parity','spectral','pilot','deep','shallow','hist','net','net_ideal','net_deph','net_retuned','connected']):
        label={'net':'depth2_coh','net_deph':'depth2_coh','net_ideal':'depth2_coh','net_retuned':'deph'}.get(key,key)
        r=None if key in ['pilot','spectral','hist'] else Rule(**p[label])
        if key.startswith('net'):r=replace(r,L=2)
        a=[]
        for j in range(4):
            start=time.perf_counter_ns()
            if key=='pilot':q=model.pilot(g,X)[1]
            elif key=='spectral':q=droplet.spectral(g,X)
            elif key=='hist':q=g.counts(X)/len(X)
            elif key.startswith('net'):
                q=full_fit(g,X,r,S,seed(w),'ideal' if key=='net_ideal' else ('deph' if key!='net' else 'coh'))
            elif key=='four':
                q=model.pilot(g,X)[1];src=q,walsh(np.sqrt(q)),None,order(g)
                z=np.stack([fwht(g.counts(u).astype(float))/np.sqrt(len(u)) for u in np.array_split(X,4)],axis=1)
                z[0]=0.
                q=decode(src,r,sig(src,z[src[-1]],r,seed(w)))
            else:
                src=source(g,X);q=decode(src,r,sig(src,None,r,seed(w)))
            values=model.query(g,q,points)
            elapsed=(time.perf_counter_ns()-start)/1.e6
            if j:a.append(elapsed)
            else:
                assert np.isfinite(values).all() and abs(H(q,W.mean(0))-w['res'][key])<1e-9,key
        times[key]=a
    return dict(seed=w['seed'],case=w['case'],n=w['n'],times=times)
def median(w,k):return float(np.median([np.median(r['times'][k]) for r in w]))
def collect():
    meta=[platform.platform(),platform.python_version(),np.__version__];p=read('policy')
    runs=[];main={r['seed']:r for r in get()+get('repeat')}
    seen=set()
    for r in read('net'):
        key=r['case'],r['n'],r['part']
        if key in seen:continue
        seen.add(key);one=main[r['seed']];one['res'].update(r['res'])
        runs.append(timed(one,p[str(r['n'])]))
    assert len(runs)==30
    return dict(env=meta,rows=runs)
if __name__=='__main__':
    data=read('time') if '--read' in sys.argv else collect()
    if '--save' in sys.argv:Path('guard_time.json').write_text(json.dumps(data))
    rows=data['rows'];print(data['env'])
    for key in sorted(rows[0]['times']):
        print(key,median(rows,key),*[median([v for v in rows if v['n']==n],key) for n in ds.SIZES])
