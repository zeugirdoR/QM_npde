"""Post-hoc shot sensitivity on the 64 new mixture samples, with exact and sampled validation."""
import numpy as np
from math import sqrt
from scipy.stats import t
import json,time
from pathlib import Path
import local,truth,fast_control,tensor_control
from roots import Grid,validation_loss
COUNTS=(65536,262144,1048576,4194304)
def run():
    rows=[x for x in json.loads(Path('followup.json').read_text()) if x['group']=='fresh']
    g=Grid(4,3);W=truth.continuous_weights('mixture',g);out=[]
    for r in rows:
        seed=r['seed']
        X=truth.data('mixture',g,4096,seed)
        times={}
        for key,fun in [('fast',fast_control.fit),('tt',lambda g,x:tensor_control.fit(g,x)[0]),('joint',local.fit)]:
            start=time.perf_counter_ns()
            pred=fun(g,X)
            times[key]=(time.perf_counter_ns()-start)*1.e-6
            assert abs(truth.assess(pred,W)['H']-r['scores'][key]['H'])<1.e-10
        ids=g.labels(X);s=3*len(ids)//4
        v=np.bincount(ids[s:],minlength=g.M)
        path={j:q for j,q,_,_ in local.path(g,local.models(ids[:s],g.M))}
        output={j:q for j,q,_,_ in local.path(g,local.models(ids,g.M))}
        res={}
        for S in COUNTS:
            rng=np.random.default_rng(seed+53+(S-65536))
            def obs(q):
                n=rng.multinomial(S,q/q.sum())
                assert n.sum()==S
                return n
            j=min(path,key=lambda j:validation_loss((obs(path[j])+.5)/(S+.5*g.M),v))
            q=obs(output[j])/S
            res[str(S)]=truth.assess(q,W)['H']
        assert abs(res['65536']-r['scores']['shots']['H'])<1.e-9
        out.append(dict(seed=seed,times=times,H=res,refs={k:r['scores'][k]['H'] for k in times}))
    Path('shot_curve.json').write_text(json.dumps(out,indent=1))
    report(out)
def report(out):
    print('Fresh 4D mixture, N=4096, trials',len(out))
    for k in ('fast','tt','joint'):
        print(k,'one-pass median CPU ms',np.median([x['times'][k] for x in out]))
    for k in ('fast','tt'):
        print('Local faster than',k,sum(r['times']['joint']<r['times'][k] for r in out))
    for S in COUNTS:
        h=np.array([r['H'][str(S)] for r in out])
        print('Shots per program',S,'H',h.mean())
        for k in ('fast','tt'):
            D=h-np.array([r['refs'][k] for r in out])
            hw=t.ppf(.975,len(out)-1)*D.std(ddof=1)/sqrt(len(out))
            print('Against',k,'wins',sum(D<0),'mean paired difference and 95% interval',D.mean(),D.mean()-hw,D.mean()+hw)
if __name__=='__main__':run()
