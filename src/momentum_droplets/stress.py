from pathlib import Path
import numpy as np,json
from roots import Grid
import truth,bench,report,fast_control,learner as ln,check
from math import sqrt

def oracle_scores(q,W):
    # Projection of the true continuous root onto the grid-root subspace.
    a=W.mean(0)
    m=np.linalg.norm(a)
    return float(sqrt(max(0.,1.-m))),float(np.linalg.norm(np.sqrt(q)-a/m)/sqrt(2))
def run():
    items=[]
    for (law,N),group in report.groups(report.read()):
        g=Grid(group[0]['d'],group[0]['bits']);W=truth.continuous_weights(law,g)
        for r in group:
            seed=r['seed'];X=truth.data(law,g,N,seed);n=g.counts(X)
            pilot,rule=fast_control.fit(g,X,True)
            primary,m=ln.fit(g,n,detail=True)
            q,a=ln.fit(g,n,detail=True,pilot=pilot)
            scores={}
            def add(label,Q):
                scores[label]=truth.assess(Q,W)
            add('adaptive',q);add('primary',primary);add('grid',pilot)
            for k,v in [('primary','momentum'),('adaptive','adaptive'),('grid','grid')]:
                assert abs(scores[k]['H']-r['stats'][v]['H'])<1.e-10
            for L in [4096,65536,262144,1048576,4194304]:
                f=np.random.default_rng(seed+753+L).multinomial(L,q)/L
                add('S'+str(L),f)
            for rank,it in [(1,8),(2,8),(4,1),(4,3),(4,24)]:
                add('r%d_i%d'%(rank,it),ln.fit(g,n,pilot=pilot,rank=rank,iters=it)[0])
            f=m['mom'];kd=ln.order(g)
            pk=abs(check.mom(g,primary))
            gap=float(max(pk-abs(f)))
            # A lower bound on distance to any nonnegative empirical convolution.
            assert gap>=-1e-12
            floor,diff=oracle_scores(primary,W)
            metrics=dict(floor=floor,primary_grid_gap=diff,n_high=int(np.sum(m['keep']&(kd>=3))),
              monotone_max=max(np.diff(m['history'])),mean_shift=float(np.linalg.norm(np.sqrt(q)-np.sqrt(pilot))/sqrt(2)),
              conv_gap=gap,convolution_tv_bound=max(0.,gap/2))
            if law=='joint':
                h=sum((1 if i<5 else 3)*4**i for i in range(6))
                grid_h=abs(f[h]);metrics.update(hit=bool(m['keep'][h]),phat=float(grid_h),learned=float(pk[h]),pair=float(abs(check.mom(g,ln.fit(g,n,max_order=2)[0])[h])))
                # Strongest empirical character, chosen from all nonzero frequencies.
                U=np.argmax(abs(f[1:]))+1
                bindex=np.arange(g.M)
                freq=(U>>(2*np.arange(6)))%4
                labels=(((bindex[:,None]>>(2*np.arange(6)))%4)@freq)%4
                ids,total=np.unique(labels,return_counts=True)
                hist=np.bincount(labels,weights=n,minlength=4)
                z=np.zeros(4);z[ids]=hist[ids]/N/total
                add('subgroup',z[labels])
            items.append(dict(seed=seed,N=N,law=law,metrics=metrics,rule=str(rule),stats=scores))
        print(law,N,len(items),flush=True)
    Path('stress.json').write_text(json.dumps(items,separators=(',',':')))
    show(items)
def show(items):
    print('model, mean H and difference with grid')
    for k in items[0]['stats']:
        print(k,report.val(items,k).mean(),report.interval(items,k,'grid'),sum(report.val(items,k)<report.val(items,'grid')-1.e-12))
    print('pilot choice',report.Counter(x['rule'] for x in items))
    for k in ('conv_gap','mean_shift','n_high','monotone_max'):
        v=np.array([x['metrics'][k] for x in items]);print(k,v.min(),np.median(v),v.max(),(v>1.e-10).sum())
    joint=[r for r in items if r['law']=='joint']
    print('six-way subgroup',report.val(joint,'subgroup').mean(),report.interval(joint,'primary','subgroup'))
    for k in joint[0]['metrics']:
        v=np.array([r['metrics'][k] for r in joint]);print('joint',k,v.mean(),v.min(),v.max())
if __name__=='__main__':run()
