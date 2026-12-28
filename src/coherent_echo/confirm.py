"""Independent replication using a frozen five-way validation decision on 576 datasets."""
from pathlib import Path
import time,sys,json
import numpy as np
from scipy.stats import t
from collections import Counter
import fast_control,protected,truth,trials
from roots import Grid,validation_loss
def trial(g,W,law,N,seed):
    X=truth.data(law,g,N,seed);tr,va,n=g.split(X)
    base,key=fast_control.fit(g,X,True)
    pilot=fast_control._candidate(g,tr,key)
    cand=trials.candidates(g,pilot)
    final={'base':base}
    def predict(k):
        if k not in final:
            final[k]=protected.law(g,np.sqrt(base),'AB' if k=='reflected' else k,reflect=k=='reflected')
        return final[k]
    H=lambda p:truth.assess(p,W)['H']
    best=min(cand,key=lambda k:validation_loss(cand[k],va))
    rng=np.random.default_rng(seed+669032);R=16*g.M
    scores=[];chosen=[]
    for j in range(6):
        val={k:rng.multinomial(R,p)/R for k,p in cand.items()}
        sel=min(val,key=lambda k:validation_loss(val[k],va))
        q=predict(sel)
        y=rng.multinomial(R,q)/R
        scores.append([H(q),H(y),H(base if sel=='base' else y)])
        chosen.append(sel)
    return dict(case=law,n=N,seed=seed,key=key,ideal=best,choices=chosen,
                H=[H(base),H(predict(best)),*np.mean(scores,0).tolist()])
def summary(rows):
    print('exact selection',Counter(x['ideal'] for x in rows))
    print('shot selection across six validation draws',Counter(k for r in rows for k in r['choices']))
    groups={}
    for r in rows:groups.setdefault((r['case'],r['n']),[]).append(r['H'])
    A=np.array(list(groups.values()));assert A.shape==(12,48,5)
    print('classical, exact, sampled selection only, full measurement, skip final measurement for no interaction')
    print(A.mean((0,1)))
    for i,k in enumerate(groups):print(k,np.round(A[i].mean(0),7))
    for j in range(1,5):
        x=A[:,:,j]-A[:,:,0]
        # The populations and sample sizes are fixed strata. Equal-weight paired differences.
        v=x.var(axis=1,ddof=1)/x.shape[1]
        se=np.sqrt(v.sum())/len(v);df=v.sum()**2/np.sum(v**2/(x.shape[1]-1))
        h=t.ppf(.975,df)*se
        print(j,'mean delta, interval',np.array([x.mean(),x.mean()-h,x.mean()+h]),'wins ties losses',sum((x<0).ravel()),sum((x==0).ravel()),sum((x>0).ravel()))
if __name__=='__main__':
    p=Path('confirm.json')
    if '--read' in sys.argv:rows=json.loads(p.read_text())
    else:
        rows=[];now=time.perf_counter()
        for j,(case,d,b) in enumerate(truth.CASES):
            g=Grid(d,b);W=truth.continuous_weights(case,g)
            for N in truth.SIZES:
                rows.extend(trial(g,W,case,N,703286000+j*100000+N+13*k) for k in range(48))
            print(case,len(rows),round(time.perf_counter()-now,2),flush=True)
        if '--save' in sys.argv:p.write_text(json.dumps(rows,separators=(',',':')))
        else:
            old=json.loads(p.read_text());assert len(old)==len(rows)
            for x,y in zip(rows,old):
                assert all(x[k]==y[k] for k in ['case','n','seed','key','ideal','choices'])
                assert np.allclose(x['H'],y['H'],rtol=0,atol=1e-10)
    summary(rows)
