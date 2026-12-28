"""Wall time of full-grid density preparation and queries after and before kernel reuse."""
import os
for k in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS','OMP_NUM_THREADS']:os.environ[k]='1'
from mh_test import *
import platform
KEYS=['net','full_net','pinch','pop','free','local','smooth','uniform','off','pilot','pilot_net','spectral','second','matched_pinch','matched_pop','matched_second','strong_net','deep','product','host']
def specification(kind,cfg):
    if kind=='strong_net' or kind=='deep':return 'net',[.55,1.1,1.]
    if kind in ['host','off','pilot','spectral']:return kind,None
    if kind.startswith('matched_'):return kind.split('_')[1],cfg['net']
    return kind.removeprefix('pilot_').removeprefix('full_'),cfg[kind]
def cache(g,kind,cfg):
    key,c=specification(kind,cfg)
    if c is None:return None
    a,t,l=c
    if key=='net':return kernel(g,a,t,L=(2*g.m if kind=='deep' else g.m)),l
    if key=='pinch':return midpoint(launch(g,a)),l
    if key=='second':
        W,r=second(g,a)
        return W,l*r*t*t if kind=='matched_second' else l
    if key=='product':return marginal_rates(kernel(g,a,t)),l
    if key=='local':return None,l
    return rates(g,'smooth' if key=='uniform' else key,a,t),l
def run(g,X,Q,kind,cfg,K,strings):
    if kind=='pilot':q=model.pilot(g,X)[1]
    elif kind=='spectral':q=droplet.spectral(g,X)
    elif kind=='host':
        # Classical row scan, randomized input and echo schedule, plus a
        # placeholder histogram of S outcomes. No hardware clock is implied.
        ids=g.labels(X);a,t,l=cfg['net'];S=len(strings)
        rng=np.random.default_rng(182751)
        draws=ids[rng.integers(len(X),size=S)]
        enable=rng.random(S)<l
        theta=angles(g.m,g.bits,a)
        q=np.bincount(strings,minlength=g.M)/S
    else:
        p=model.pilot(g,X)[1] if kind=='pilot_net' else g.counts(X)/len(X)
        if kind=='off':q=p
        else:
            W,l=K
            if kind=='local':q=mh_local.local(p,g.bits,*cfg[kind][:2],g.m)
            elif W.ndim==1:q=flip(p,W)
            else:q=W@p
            q=p+l*(q-p)
    return q,model.query(g,q,Q)
def measure(rows):
    out=[];last=None;bank={}
    for rec in sorted(rows,key=lambda r:(r['d'],r['b'],r['n'])):
        g,X,W=ds.data(rec);rng=np.random.default_rng(rec['seed']+4912)
        Q=rng.random((1024,g.d));strings=rng.integers(g.M,size=16384)
        cfg=policy(rec['n']);tag=(g,rec['n'])
        if last!=tag:
            last=tag;bank={k:cache(g,k,cfg) for k in KEYS}
        times={k:[] for k in KEYS}
        for i in range(8):
            for k in rng.permutation(KEYS):
                a=time.perf_counter_ns();q,v=run(g,X,Q,k,cfg,bank[k],strings);ms=(time.perf_counter_ns()-a)/1.e6
                if i:times[k].append(ms)
                else:
                    assert len(v)==1024 and np.isfinite(v).all()
                    if k!='host':assert abs(score(q,W.mean(0))-rec['res'][k])<1e-9,(k,rec['case'])
        out.append(dict(case=rec['case'],seed=rec['seed'],n=rec['n'],ms=times))
        if len(out)%12==0:print('timed',len(out),flush=True)
    return out
def setup():
    out=[]
    for g in [Grid(6,1),Grid(4,2),Grid(3,3),Grid(5,2),Grid(4,3)]:
        cfg=policy(4096);a,t,l=cfg['net'];rng=np.random.default_rng(91914)
        p=rng.random(g.M);p/=p.sum();times=[]
        for rep in range(4):
            start=time.perf_counter_ns();K=kernel(g,a,t);t1=time.perf_counter_ns();pred=K@p;t2=time.perf_counter_ns()
            # Probability column of a single logical input without the matrix.
            v=np.zeros((g.M,1));v[0]=1.
            A=angles(g.m,g.bits,a)
            y=act(np.ascontiguousarray(act(v,A)*np.exp(-1j*t*count(g.m))[:,None]),A,True)
            c=abs(y[:,0])**2;t3=time.perf_counter_ns()
            assert np.max(abs(c-K[:,0]))<2e-12
            t4=time.perf_counter_ns();q=mh_local.local(p,g.bits,*cfg['local'][:2],g.m);t5=time.perf_counter_ns()
            del K
            if rep:times.append(np.array([t1-start,t2-t1,t3-t2,t5-t4])/1.e6)
        out.append([g.M,*np.median(times,0)])
    return out
def report_time(db):
    print(db['machine'])
    for st in [False,True]:
        u=[r for r in db['rows'] if r['case'].startswith('sign')==st]
        print('stress' if st else 'ordinary',len(u),'ms, median paired ratio to exact')
        z=np.array([np.median(r['ms']['net']) for r in u])
        for k in KEYS:
            v=np.array([np.median(r['ms'][k]) for r in u])
            print(k,'%.6f %.5f'%(np.median(v),np.median(v/z)))
    print('D, fresh kernel, cached matrix-vector, single column, local full law in ms')
    for v in db['setup']:print(*v)
if __name__=='__main__':
    f=Path('mh_time.json')
    if '--read' in sys.argv:report_time(json.loads(f.read_text()));sys.exit()
    seen=defaultdict(int);rows=[]
    for r in json.loads(Path('mh_main.json').read_text()):
        key=r['case'],r['n']
        if r['part']=='main' and seen[key]<3:rows.append(r);seen[key]+=1
    data=dict(machine=[platform.platform(),platform.python_version(),np.__version__],rows=measure(rows),setup=setup())
    report_time(data)
    if '--save' in sys.argv:f.write_text(json.dumps(data))
