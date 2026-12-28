"""Raw observations to 1,024 queries, with zero device time charged on the host paths."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
from pathlib import Path
import sys,time,json,platform
from collections import Counter
import numpy as np
import population as m,turns as tr,model,estimator as est,memory_gate,pair_gate,growth,pair_tune,truth,study as sc
from settings import A,T,AD,TD,INDEPENDENT,SHARED
from roots import Grid
NAMES=['pilot','gradient','dual','overlap','independent','shared','dephased','coherent','compact','direct','instant','host','dhost']
def pair_angles():
    Y=np.load('pair_dev.npy')
    return {M:{k:min((s,a,t) for s,(method,a,t) in zip(y.mean(0),pair_tune.TRIAL) if method==k)[1:] for k in ('coherent','dephased','independent','shared')} for M,y in enumerate(Y,2)}
def one(g,r,pr,options):
    seed=r['seed'];X=truth.data(r['case'],g,r['n'],seed)
    rng=np.random.default_rng(seed+54524);Q=rng.random((1024,g.d));L=16384*g.M
    f=m.learn(X,g.bits);W=truth.continuous_weights(r['case'],g)
    counts={'host':rng.multinomial(L,f.exact()),'dhost':rng.multinomial(L,m.law(f.grouped(),m.gram(g.d,AD,TD,False,True)))}
    inventory={};names=NAMES.copy()
    if pr:
        M=2 if r['n']==4096 else 6
        settings=options[M];z=growth.pair_tags(f);h=growth.add_pairs(f,z,M)
        for method in ('coherent','dephased'):
            K=pair_tune.kernel(M,method,*settings[method]);law=m.law(h.grouped(),K)
            counts['pair'+('dhost' if method=='dephased' else 'host')]=rng.multinomial(L,law)
        names+=['paircoherent','paircompact','pairdephased','pairindependent','pairshared','pairhost','pairdhost']
    times={k:[] for k in names}
    for rep in range(8):
        for key in rng.permutation(names):
            start=time.perf_counter_ns()
            if key=='gradient':y=tr.source(g,X)[2]
            elif key=='pilot':y=model.pilot(g,X)[1]
            elif key in ('overlap','dual'):
                C=est.setup(g,X).build(1.)
                y=est.classical(C) if key=='overlap' else C.shrink(.30,.20)
            else:
                f=m.learn(X,g.bits)
                if key.startswith('pair'):
                    z=growth.pair_tags(f);k=key[4:]
                    if k in ('host','dhost'):
                        dep=(k=='dhost');a,t=settings['dephased' if dep else 'coherent']
                        ops=pair_gate.pair_ops(f,z,M,a,t,False,dep)
                    else:
                        h=growth.add_pairs(f,z,M)
                        if k=='compact':y=m.compact(h,pair_tune.kernel(M,'coherent',*settings['coherent']))
                        elif k=='shared':
                            u=tr.walsh(h.c*(h.labels==0));v=np.sqrt(f.p)-u;y=u*u+v*v+2*settings[k][0]*u*v
                        else:y=m.law(h.grouped(),pair_tune.kernel(M,k,*settings[k]))
                elif key=='coherent':y=f.exact()
                elif key=='dephased':y=m.law(f.grouped(),m.gram(g.d,AD,TD,False,True))
                elif key=='independent':y=m.law(f.grouped(),m.independent(g.d,INDEPENDENT))
                elif key=='shared':
                    u=tr.walsh(f.c*(f.labels==0));v=np.sqrt(f.p)-u;y=u*u+v*v+2*SHARED*u*v
                elif key=='compact':y=m.compact(f)
                elif key=='direct':y=m.explicit(f.c,f.labels,g.d,A,T)
                elif key in ('host','dhost'):
                    dep=(key=='dhost');a,t=(AD,TD) if dep else (A,T)
                    ops=memory_gate.optimized_ops(f.p,f.labels,g.d,a,t,False,dep)
                if key in counts or key=='instant':
                    c=counts['host' if key=='instant' else key]
                    if c.shape!=(g.M,) or c.min()<0 or c.sum()!=L:raise ValueError
                    y=c/L
            answer=model.query(g,y,Q);elapsed=(time.perf_counter_ns()-start)/1.e6
            if rep:times[key].append(elapsed)
            assert len(answer)==1024 and np.min(answer)>=0
            if key in counts:
                inv=dict(Counter(o[0] for o in ops));del ops
                assert inv==inventory.setdefault(str(key),inv)
            elif key!='instant':
                ref=pr['res'][('coherent' if key=='paircompact' else key[4:])+'grow'] if key.startswith('pair') else r['res']['coherent' if key in ('direct','compact') else key]
                assert abs(truth.assess(y,W)['H']-ref)<1.e-9
    print(r['case'],r['n'],'D',g.M,'gates',sum(inventory['host'].values()),sum(inventory['dhost'].values()),'ms',np.round([np.median(times[k]) for k in names],3),flush=True)
    return dict(case=r['case'],n=r['n'],seed=seed,D=g.M,shots=L,times=times,inventory=inventory)
def report(rows):
    for k in list(dict.fromkeys(key for r in rows for key in r['times'])):
        rs=[r for r in rows if k in r['times']]
        times=np.array([np.median(r['times'][k]) for r in rs])
        target='paircoherent' if k.startswith('pair') else 'coherent'
        print(k,len(rs),'median ms',np.median(times),'faster than exact',sum(times<[np.median(r['times'][target]) for r in rs]))
        if 'host' in k:
            g=np.array([sum(r['inventory'][k].values()) for r in rs])
            print('gates min median max',min(g),np.median(g),max(g),'median total',np.median(g*np.array([r['shots'] for r in rs])))
if __name__=='__main__':
    if '--read' in sys.argv:report(sc.read('timing.json'));sys.exit()
    print(platform.platform(),platform.python_version(),NAMES)
    out=[];rows=sc.read('results.json');pair={r['seed']:r for r in sc.read('pair.json')};opts=pair_angles()
    for i,(name,d,bits) in enumerate(truth.CASES):
        g=Grid(d,bits)
        for r in rows[96*i:96*i+96:48]:out.append(one(g,r,pair.get(r['seed']),opts))
    report(out)
    if '--save' in sys.argv:Path('timing.json').write_text(json.dumps(out,separators=(',',':')))
    else:
        for a,b in zip(out,sc.read('timing.json')):assert a['inventory']==b['inventory']
