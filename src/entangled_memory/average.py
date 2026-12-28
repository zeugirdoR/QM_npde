"""Evaluate random order symmetrization of complete selected estimators."""
from pathlib import Path
import numpy as np,time,json
import memory,truth,report,bench
from roots import Grid

def H(p,q):return float(np.linalg.norm(np.sqrt(p)-np.sqrt(q))/np.sqrt(2))
def run():
    rows=report.read();out=[]
    for (law,n),r in report.groups(rows):
        g=Grid(r[0]['d'],r[0]['bits']);pts=bench.cells(g)
        if n==4096:W=truth.continuous_weights(law,g)
        for row in r[::8]:
            seed=row['seed'];X=truth.data(law,g,n,seed)
            s=n*3//4;rg=np.random.default_rng(seed+403)
            mats=[];hs=[];rules=[]
            for i in range(8):
                if i==0:Z=X
                else:Z=np.vstack([rg.permutation(X[:s]),rg.permutation(X[s:])])
                m=memory.fit(Z,g.bits,'ideal');p=m.pdf(pts)/g.M
                rules.append(m.rules);mats.append(p);hs.append(truth.assess(p,W)['H'])
            pbar=np.mean(mats,axis=0);hm=truth.assess(pbar,W)['H']
            assert hm*hm<=np.mean(np.square(hs))+1e-11
            assert abs(hs[0]-row['stats']['ideal']['H'])<1e-10
            item=dict(seed=seed,law=law,N=n,H=hs,mixture=hm,
                 gap=float(np.mean(np.square(hs))-hm**2),rule_changes=sum(u!=rules[0] for u in rules[1:]),
                 rotation=float(np.mean([H(mats[0],p) for p in mats[1:]])),
                 hist=row['stats']['hist']['H'],sine=row['stats']['sine']['H'])
            out.append(item)
        print('done',law,n,flush=True)
        Path('average.json').write_text(json.dumps(out,indent=1))
    summarize(out)
def summarize(out):
    print('sets',len(out),'mean H of orders',np.mean([r['H'] for r in out]))
    for k in ['mixture','hist','sine','gap','rotation','rule_changes']:
        print(k,'mean',np.mean([r[k] for r in out]),'median',np.median([r[k] for r in out]))
    print('strict convexity wins',sum(r['gap']>1e-12 for r in out),
          'of',len(out),'different selected rules',sum(r['rule_changes'] for r in out),'of',7*len(out))
if __name__=='__main__':run()
