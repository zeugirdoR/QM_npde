"""CPU timing from raw observations through 1024 queries, excluding offline calibration."""
import os
for k in ['MKL_NUM_THREADS','OMP_NUM_THREADS','BLIS_NUM_THREADS','OPENBLAS_NUM_THREADS']:os.environ[k]='1'
from xc_test import *
import platform
BASE=['off','pilot','spectral']
def run_once(g,X,Q,k,s,l,src,seed,cache):
    if k=='off':q=g.counts(X)/len(X)
    elif k=='pilot':q=model.pilot(g,X)[1]
    elif k=='spectral':q=droplet.spectral(g,X)
    else:
        sd1,sd2=(80949,170271) if src=='refit' else (1234551,98231137)
        q=predict(g,X,s,l,65536,seed+sd1,seed+sd2,cache)
    return q,model.query(g,q,Q)
def measure(r,src):
    g,X,W=ds.data(r);rng=np.random.default_rng(r['seed']+4199)
    Q=rng.random((1024,g.d))
    if src=='refit':
        cfg={k:(Spec(**s),l) for k,(s,l) in refit_policy(r['n']).items()}
        keys=['echo','deph','cross','walk','matched']
    elif src=='fine':
        cfg=params(r['n'],True);keys=['shallow','shallow_deph','matched_deph','shallow_local','cross','walk']
    else:
        cfg=params(r['n']);keys=['net','deph','mid','local','walk','cross']
    times={}
    for k in rng.permutation(keys+BASE):
        s,l=cfg.get(k,(None,0.));cached=None
        # Compact regime: report equal lookup access as well as cold deployment.
        if src=='main' and k not in BASE and not s.mode.startswith('local'):
            cached=cumulative(bank(g,s)[s.mode])
        tt={'fresh':[],'lookup':[]}
        for rep in range(4):
            for typ in (['fresh','lookup'] if cached is not None else ['fresh']):
                start=time.perf_counter_ns()
                q,v=run_once(g,X,Q,k,s,l,src,r['seed'],cached if typ=='lookup' else None)
                ms=(time.perf_counter_ns()-start)*1.e-6
                if rep:tt[typ].append(ms)
                else:
                    assert np.isfinite(v).all() and len(v)==1024 and abs(q.sum()-1)<1.e-10
                    label=k if k in BASE or src=='refit' else k+'_65536'
                    if (src!='main' or k in BASE or k in ('mid','net') and ((typ=='lookup') or s.depth!=2) or k not in ('mid','net') and typ=='fresh'):
                        assert abs(score(q,W.mean(0))-r['res'][label])<2e-9,(k,typ,r['seed'])
        times[k]=tt
    return dict(case=r['case'],n=r['n'],seed=r['seed'],source=src,times=times)
def summary(data):
    print(data['machine'])
    for src in ['main','fine','refit']:
        w=[r for r in data['rows'] if r['source']==src]
        print(src,len(w))
        for k in sorted(w[0]['times']):
            v=lambda t:np.median([np.median(r['times'][k][t]) for r in w])
            print(k,'%.6f'%v('fresh'),'%.6f'%v('lookup') if w[0]['times'][k]['lookup'] else '-')
if __name__=='__main__':
    f=Path('xc_time.json')
    if '--read' in sys.argv:summary(json.loads(f.read_text()));sys.exit()
    out=[];start=time.time()
    for tag in ['refit','main','fine']:
        records=json.loads(Path('xc_'+tag+'.json').read_text())
        if tag=='refit':records=records['rows']
        counts=defaultdict(int)
        for r in records:
            key=r['case'],r['n']
            if r['part'] in ('main','follow') and not key[0].startswith('sign') and counts[key]<2:
                out.append(measure(r,tag));counts[key]+=1
                if len(out)%6==0:print('timed',len(out),round(time.time()-start,2),flush=True)
    data=dict(machine=[platform.platform(),platform.python_version(),np.__version__],rows=out)
    summary(data)
    if '--save' in sys.argv:f.write_text(json.dumps(data))
