"""Additional checks for larger scattering angles, shot costs and logical gate inventory."""
from collections import Counter
from pathlib import Path
import json,numpy as np
import report,truth,pair,circuit
from roots import Grid
from math import pi
def inventory(g,n,mask,theta,beta,check=False):
    m=g.m;p=list(range(m));q=list(range(m,2*m));work=2*m+2
    # Exact count for the prefix-tree loaders including negative controls.
    ops=Counter()
    for r in range(m):
        groups=n.reshape(1<<r,2,-1).sum(axis=2)
        keys=np.flatnonzero(groups[:,1]>0);j=len(keys)
        if r==0:ops['ry']+=2*j
        else:
            ops['ry']+=4*j;ops['cx']+=4*j;ops['ccx']+=4*(r-1)*j
            ops['x']+=4*sum(r-int(z).bit_count() for z in keys)
    for part in (circuit.axes(g,p)*3,circuit.exchange(p,q,mask,theta,work),circuit.scatter(g,p,q,beta,work)):
        ops.update(t[0] for t in part)
    if check:
        real=Counter(i[0] for i in circuit.build(g,n,mask,[('E',theta),('S',beta)]))
        assert ops==real,(ops,real)
    return dict(qubits=4*m,gates=sum(ops.values()),**ops)
def run():
    rows=[]
    for (law,N),r in report.groups(report.read()):
        g=Grid(r[0]['d'],r[0]['bits']);W=truth.continuous_weights(law,g)
        for i,x in enumerate(r):
            seed=x['seed'];X=truth.data(law,g,N,seed);n=g.counts(X)
            v,l,mask=pair.spectral(g,n);q,info=pair.apply(v,l,g.M)
            stats={'base':truth.assess(q,W)['H']}
            for name,angle in [('plus',pi/4),('minus',-pi/4),('mild',pi/16),('swap',pi/2)]:
                y,_=pair.apply(v,l,g.M,beta=angle)
                stats[name]=truth.assess(y,W)['H']
            for L in [4096,65536,1048576]:
                y=np.random.default_rng(seed+41).multinomial(L,q)/L
                stats['L'+str(L)]=truth.assess(y,W)['H']
            assert abs(stats['base']-x['stats']['both']['H'])<1.e-10
            assert abs(stats['L65536']-x['stats']['shots']['H'])<1.e-10
            ops=inventory(g,n,mask,info['theta'],info['beta'],i==0)
            rows.append(dict(seed=seed,stats=stats,ops=ops))
    Path('stress.json').write_text(json.dumps(rows,indent=1))
    for k in rows[0]['stats']:print(k,np.mean([r['stats'][k] for r in rows]))
    for k in rows[0]['ops']:
        a=[r['ops'][k] for r in rows];print(k,min(a),np.median(a),max(a))
if __name__=='__main__':run()
