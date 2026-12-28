"""Matched ablations on the 288 strong-pilot data sets. All readouts are exact.

The reference AB family retains its original numerical decision rule. Each
control includes the identical unaltered pilot as candidate 0. In controls
with duplicate identity maps we prefer the earlier candidate within 1e-12,
including after a transform that agrees with the pilot to 1e-12 in L1.
"""
from pathlib import Path
from collections import Counter
import sys, json
import numpy as np
from scipy.fft import fftn, ifftn
import strong, truth, scales as sc
from study import interval
from roots import Grid

TOL=1.e-12
METHODS=('selector','unscaled_AB','phase_only','root_fft','density_fft','scaled_AB')


def controls(g, p, policies):
    """Build controls with the same policy order and the same pilot."""
    engine=sc.Engine(g,np.sqrt(p),'base',False)
    dims=(g.B,)*g.d
    root=ifftn(np.sqrt(p).reshape(dims))
    density=ifftn(p.reshape(dims))
    laws={key:[p] for key in METHODS[2:5]}
    for gain in policies:
        w=gain[sc.bands(g)].reshape(dims)
        a=fftn(root*w).real.ravel()**2
        b=np.maximum(0.,fftn(density*w).real.ravel())
        for key,q in (('phase_only',engine.predict(gain)),('root_fft',a/a.sum()),('density_fft',b/b.sum())):
            # Roundoff in zero cells can become appreciable after taking square roots.
            if np.abs(q-p).sum()<=TOL:q=p
            laws[key].append(q)
    return {k:np.stack(v) for k,v in laws.items()}


def run(g,W,row):
    case,N,seed=row['case'],row['n'],row['seed']
    X=truth.data(case,g,N,seed)
    train,full,rule,tr,va,n=strong.split(g,X)
    assert rule==row['rule']
    h=va/va.sum()
    A=strong.laws(g,train,tr)
    scores=sc.score(A,h)
    k=int(np.argmin(scores))
    assert k==row['exact']
    picks={'selector':0,'unscaled_AB':int(np.argmin(scores[:2])),'scaled_AB':k}
    G=sc.policies(g,tr);F=sc.policies(g,n)
    for key,laws in controls(g,train,G).items():
        score=sc.score(laws,h)
        picks[key]=int(np.flatnonzero(score<=score.min()+TOL)[0])
    # Full-data refits and truth are used after all choices have been frozen.
    refits=controls(g,full,F)
    res={}
    for key in METHODS:
        j=picks[key]
        if key in refits:res[key]=truth.assess(refits[key][j],W)['H']
        else:res[key]=row['refit_H'][j]
    assert res['scaled_AB']==row['res']['exact']
    assert abs(res['selector']-truth.assess(full,W)['H'])<1.e-10
    return dict(case=case,n=N,seed=seed,rule=rule,picks=picks,res=res,
                scaled_train_nonidentity=bool(k>0 and np.any(G[k-1]<1.-TOL)),
                scaled_refit_nonidentity=bool(k>0 and np.any(F[k-1]<1.-TOL)),
                plugin=bool(k==len(F)))


def report(rows):
    assert len(rows)==len({r['seed'] for r in rows})==288
    assert sorted(Counter((r['case'],r['n']) for r in rows).values())==[24]*12
    print('Exact probabilities. Each model includes the same candidate-0 pilot.')
    print('Differences and wins/ties/losses are for the named row minus scaled_AB. Negative favors the row.')
    print('Intervals are stratified paired 95% t intervals. Comparison tolerance 1e-12.')
    for case in ['all']+[x[0] for x in truth.CASES]:
        s=[r for r in rows if r['case']==case or case=='all']
        print(case,len(s),'AB pilot, identity, policy index >1, nonidentity training, nonidentity refit, plug-in:',
              sum(r['picks']['scaled_AB']==0 for r in s),sum(r['picks']['scaled_AB']==1 for r in s),
              sum(r['picks']['scaled_AB']>1 for r in s),
              *(sum(r[field] for r in s) for field in ('scaled_train_nonidentity','scaled_refit_nonidentity','plugin')))
        for key in METHODS:
            vals=np.array([r['res'][key] for r in s])
            delta=vals-np.array([r['res']['scaled_AB'] for r in s])
            print(key,round(vals.mean(),8),interval(s,key,'scaled_AB'),
                  int(sum(delta< -TOL)),int(sum(abs(delta)<=TOL)),int(sum(delta>TOL)),
                  'pilot',sum(r['picks'][key]==0 for r in s))


if __name__=='__main__':
    path=Path('ablate.json')
    if '--read' in sys.argv:rows=json.loads(path.read_text())
    else:
        src=json.loads(Path('strong.json').read_text());rows=[]
        for case,d,b in truth.CASES:
            g=Grid(d,b);W=truth.continuous_weights(case,g)
            rows.extend(run(g,W,r) for r in src if r['case']==case)
            print('Completed',case,len(rows),flush=True)
        assert [r['seed'] for r in rows]==[r['seed'] for r in src]
        if '--save' in sys.argv:path.write_text(json.dumps(rows,separators=(',',':')))
        else:
            prev=json.loads(path.read_text());assert len(prev)==len(rows)
            for x,y in zip(rows,prev):
                assert all(x[k]==y[k] for k in x if k!='res')
                assert all(abs(v-y['res'][k])<1.e-10 for k,v in x['res'].items())
    report(rows)
