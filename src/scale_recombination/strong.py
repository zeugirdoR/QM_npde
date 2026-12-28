"""Independent strong-pilot replication on the 288 fixed fresh.json data sets.

Candidate 0 is the unmodified classical selector. Candidates 1 through K are
the reflected protected AB echo with scales.policies, in their original order.
Training and phase validation use a shared held-out quarter as in study.py.
The refit oracle is strictly diagnostic, evaluated only after model decisions.
"""
from pathlib import Path
import json,sys
from collections import Counter
import numpy as np
import truth,fast_control,scales as sc
from study import interval
from roots import Grid,validation_loss


def split(g,X):
    tr,va,n=g.split(X)
    keys=['fourier','cosine','empirical']+list(range(g.bits))
    train={k:fast_control._candidate(g,tr,k) for k in keys}
    key=min(keys,key=lambda k:validation_loss(train[k],va))
    return train[key],fast_control._candidate(g,n,key),key,tr,va,n


def laws(g,p,counts):
    engine=sc.Engine(g,np.sqrt(p),'AB',True)
    gain=sc.policies(g,counts)
    # Index 1 is the unit-gain *interacting* model, distinct from index 0.
    return np.vstack([p]+[engine.predict(v) for v in gain])


def run(g,W,row):
    case,N,seed=row['case'],row['n'],row['seed']
    X=truth.data(case,g,N,seed)
    train,full,rule,tr,va,n=split(g,X)
    test=va/va.sum()
    A=laws(g,train,tr);B=laws(g,full,n)
    K=len(A);R=16*g.M
    assert K==row['K']+1 and A.shape==B.shape
    k=int(np.argmin(sc.score(A,test)))
    rng=np.random.default_rng(seed+788294)
    choices=[];histograms=[]
    for _ in range(6):
        measured=np.stack([rng.multinomial(R,p)/R for p in A])
        j=int(np.argmin(sc.score(measured,test)))
        choices.append(j)
        histograms.append(rng.multinomial(R,B[j])/R)
    # The selector and fitted probabilities above do not use W.
    H=lambda p:truth.assess(p,W)['H']
    err=np.array([H(p) for p in B])
    sampled=np.array([H(p) for p in histograms])
    assert abs(err[0]-row['res']['selector'])<1.e-10
    oracle=int(np.argmin(err))
    res=dict(selector=err[0],exact=err[k],measured_selection=err[choices].mean(),
             measured=sampled.mean(),skip_pilot_sampling=np.where(np.asarray(choices)==0,err[0],sampled).mean(),
             oracle=err[oracle],oracle_AB_only=err[1:].min())
    return dict(case=case,n=N,seed=seed,rule=rule,K=K,L=R,exact=k,
                shots=choices,oracle=oracle,res=res,refit_H=err.tolist(),readout_H=sampled.tolist())


def report(rows):
    assert len(rows)==len({r['seed'] for r in rows})==288
    assert sorted(Counter((r['case'],r['n']) for r in rows).values())==[24]*12
    print('288 paired inputs, 12 strata x 24. Six independent full measurement repetitions per input.')
    print('0 = unchanged selector. 1...K-1 = reflected AB policies. Validation and refit use 16D shots per active job.')
    print('Mean H, stratified paired difference from selector with 95% interval, wins ties losses (tolerance 1e-12).')
    for key in rows[0]['res']:
        x=np.array([r['res'][key] for r in rows])
        d=x-np.array([r['res']['selector'] for r in rows])
        print(key,round(x.mean(),8),interval(rows,key,'selector'),
              sum(d< -1.e-12),sum(abs(d)<=1.e-12),sum(d>1.e-12))
    print('Unchanged pilot chosen, exact',sum(r['exact']==0 for r in rows),'/',len(rows))
    print('Unchanged pilot chosen, sampled',sum(k==0 for r in rows for k in r['shots']),'/',len(rows)*6)
    print('Refit oracle restricted to the listed candidates is unavailable in deployment.')
    for law,_,_ in truth.CASES:
        f=[r for r in rows if r['case']==law]
        print(law,'selector/exact/measured/oracle',np.round([np.mean([r['res'][k] for r in f]) for k in ['selector','exact','measured','oracle']],7))


if __name__=='__main__':
    path=Path('strong.json')
    if '--read' in sys.argv:rows=json.loads(path.read_text())
    else:
        data=json.loads(Path('fresh.json').read_text())
        rows=[]
        for case,d,b in truth.CASES:
            g=Grid(d,b);W=truth.continuous_weights(case,g)
            rows.extend(run(g,W,r) for r in data if r['case']==case)
            print('Completed',case,len(rows),flush=True)
        assert [r['seed'] for r in rows]==[r['seed'] for r in data]
        if '--save' in sys.argv:path.write_text(json.dumps(rows,separators=(',',':')))
        else:
            prev=json.loads(path.read_text());assert len(prev)==len(rows)
            for x,y in zip(rows,prev):
                assert all(x[k]==y[k] for k in ('seed','rule','K','L','exact','shots','oracle'))
                for k,v in x['res'].items():assert abs(v-y['res'][k])<1.e-10
                for k in ('refit_H','readout_H'):assert np.allclose(x[k],y[k],rtol=0,atol=1.e-10)
    report(rows)
