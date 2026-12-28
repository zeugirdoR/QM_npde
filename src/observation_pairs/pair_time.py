"""Single-threaded benchmark. Read raw rows, sample, build the grid and answer queries."""
import os
for k in ['MKL_NUM_THREADS','OMP_NUM_THREADS','BLIS_NUM_THREADS','OPENBLAS_NUM_THREADS']:os.environ[k]='1'
from pair_test import *
import platform
BASE=['off','pilot','spectral']
KEYS=['echo','cs','deph','mid','cross','coord','marg']
def method(k,X,Q,g,S,r,op):
    if k=='pilot':q=model.pilot(g,X)[1]
    elif k=='spectral':q=droplet.spectral(g,X)
    elif k=='off':q=g.counts(X)/len(X)
    else:
        a,b=(994517812,7714211) if S==1024 else (10201947,801014909)
        _,q=estimate(X,g.bits,k,S,r['seed']+a,op,r['seed']+b)
    return q,model.query(g,q,Q)
def measure(r):
    g,X,W=ds.data(r)
    rng=np.random.default_rng(r['seed']+144);Q=rng.random((1024,g.d))
    label=lambda k,s:k if k in BASE or s is None else ('old_'+k if s==1024 else k+'_'+str(s))
    results={}
    for S in ([1024,65536] if r['fine'] else [1024,65536,None]):
        active=KEYS+BASE if S==1024 else KEYS
        rec={}
        for k in rng.permutation(active):
            eligible=k not in BASE and S is not None
            op=Law(g,config(len(X),k)[0]) if eligible else None
            cold=[];warm=[]
            for rep in range(6):
                for hot in ([0,1] if rep%2 else [1,0]) if eligible else [0]:
                    t=time.perf_counter_ns()
                    q,v=method(k,X,Q,g,S,r,op if hot else None)
                    dt=(time.perf_counter_ns()-t)/1.e6
                    if not rep:
                        assert len(v)==1024 and np.isfinite(v).all()
                        assert abs(score(q,W.mean(0))-r['res'][label(k,S)])<2e-9,(k,S,r['seed'])
                    else:(warm if hot else cold).append(dt)
            rec[k]=dict(cold=cold,warm=warm,states=op.stats() if op else None)
        results[str(S)]=rec
    return dict(case=r['case'],n=r['n'],seed=r['seed'],fine=r['fine'],times=results)
def show(db):
    print(db['machine'])
    for fine in [False,True]:
        rows=[r for r in db['rows'] if r['fine']==fine];print('fine',fine,len(rows))
        for S in rows[0]['times']:
            print('shots',S,'cold / warm ms, paired cold ratio to echo')
            for k in KEYS+BASE:
                if k not in rows[0]['times'][S]:continue
                def series(key,temp):return np.array([np.median(r['times'][S][key][temp]) for r in rows])
                cold=series(k,'cold');v=series(k,'warm') if rows[0]['times'][S][k]['warm'] else None
                print(k,'%.5f'%np.median(cold),'-' if v is None else '%.5f'%np.median(v),'%.5f'%np.median(cold/series('echo','cold')))
if __name__=='__main__':
    f=Path('pair_time.json')
    if '--read' in sys.argv:show(json.loads(f.read_text()));sys.exit()
    out=[];start=time.time()
    small={(r['fine'],r['seed']):r['res'] for r in json.loads(Path('pair_budget.json').read_text())}
    for tag in ['main','fine']:
        records=json.loads(Path('pair_'+tag+'.json').read_text());counts=defaultdict(int)
        for r in records:
            key=r['case'],r['n']
            if r['part']=='main' and not key[0].startswith('sign') and counts[key]<2:
                r['res'].update(small[r['fine'],r['seed']])
                out.append(measure(r));counts[key]+=1
                if len(out)%6==0:print('timed',len(out),round(time.time()-start,1),flush=True)
    data=dict(machine=[platform.platform(),platform.python_version(),np.__version__],rows=out)
    show(data)
    if '--save' in sys.argv:f.write_text(json.dumps(data))
