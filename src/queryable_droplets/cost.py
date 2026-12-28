"""Analytic ideal hardware counts from actual training routes and split lengths."""
from pathlib import Path
import json,numpy as np
from roots import Grid
import report,truth,droplet,counter

def count(r):
    g=Grid(r['d'],r['bits']);B=g.B
    X=truth.data(r['law'],g,r['N'],r['seed'])
    Z=droplet.bins(X,B);total=np.zeros_like(Z[0]);s=3*len(X)//4;L=[]
    for j,k in enumerate(r['stats']['hist']['rules']):
        for key,t in [(q,s) for q in droplet.policies(j)]+([] if k=='flat' else [(k,len(X))]):
            a,y,C=droplet.route(key,j,Z,total,B)
            v=np.bincount(a[:t]*B+y[:t],minlength=B*C).reshape(C,B)
            while v.shape[1]>1:
                v=v[:,::2]+v[:,1::2]
                L.extend(v[v>0].tolist())
        total+=Z[j]
    u=r['stats']['collision']['resources']
    assert (len(L),sum(L),max(L))==(u['splits'],u['collisions'],u['depth'])
    w=[counter.resources(x) for x in L]
    return dict(seed=r['seed'],width=max(t['width'] for t in w),**{k:sum(t[k] for t in w) for k in w[0] if k!='width'})
def run():
    cost=[count(r) for r in report.read()]
    Path('cost.json').write_text(json.dumps(cost,indent=1));summarize(cost)
def summarize(cost):
    for k in list(cost[0])[1:]:
        u=[r[k] for r in cost]
        print(k,'min, median, max',min(u),np.median(u),max(u))
if __name__=='__main__':run()
