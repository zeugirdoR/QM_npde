"""Check aggregate losses, pairings, seeds, timing and selected refits."""
import json
import numpy as np
from pathlib import Path
from scipy.stats import t
import bench as e, live as l,truth,sectors as st,replication as rep
from roots import Grid
def load(name):return json.loads(Path(name+'.json').read_text())
def eq(x,y,tol=1.e-9):np.testing.assert_allclose(x,y,rtol=0,atol=tol)
def check():
    old,new,rows,counts=map(load,['repeat','new','replication','count_study'])
    assert list(map(len,[old,new,rows,counts]))==[336,336,576,192]
    assert len({r['seed'] for r in old+new+rows+counts})==1440
    assert [r['seed'] for r in old]==[r['seed'] for r in load('fresh')]
    for tested in [old,new,rows,counts]:
        assert all(0<=v<=1 for r in tested for v in r['res'].values())
    for key,val in {'live':.1755377362,'frozen':.1755331049,'blend':.1755561303,'tangent':.1755351803,'shot32768':.1755706499,'shot131072':.1755467510}.items():
        eq(np.mean([r['res'][key] for r in rows]),val)
    assert len({(r['case'],r['n']) for r in rows})==12
    for start in range(0,len(rows),48):
        assert len({(r['case'],r['n']) for r in rows[start:start+48]})==1
    for a,b in [('live','blend'),('live','tangent'),('live','frozen'),('live','frozen_same'),('shot32768','tangent'),('shot131072','tangent')]:
        z=np.array([r['res'][a]-r['res'][b] for r in rows]).reshape(12,48)
        v=z.var(1,ddof=1)/(48*12**2)
        h=t.ppf(.975,v.sum()**2/(v@v/47))*np.sqrt(v.sum())
        check=[z.mean(),z.mean()-h,z.mean()+h];eq(check,e.interval(rows,a,b),1.e-13)
        print(a,'minus',b,'millionths',np.round(np.array(check)*1.e6,3),'wins',sum(z.ravel()<0))
    assert e.interval(rows,'live','blend')[2]<0
    assert e.interval(rows,'live','tangent')[1]<0<e.interval(rows,'live','tangent')[2]
    assert e.interval(rows,'shot131072','tangent')[1]>0
    assert min(r['info']['gain2'] for r in new[:288])>0
    suite=load('sensitivity')
    for group,src in zip(suite,(old,new)):
        assert len(group)==288
        for a,b in zip(group,src):
            assert a['seed']==b['seed']
            for k in ('live','frozen','blend'):eq(a['res'][k+'0.25'],b['res'][k])
    for label,value in zip(['live','frozen','blend'],[.5,.375,.25]):
        assert min([.125,.25,.375,.5],key=lambda t:np.mean([r['res'][label+str(t)] for r in suite[0]]))==value
    times=load('tuned_runtime')
    assert [r['seed'] for r in times]==[r['seed'] for r in rows[::48]]
    assert all(r['gates']==sum(r['inventory'].values()) and r['total']==r['shots']*r['gates'] for r in times)
    eq([np.median([np.median(r['times'][k]) for r in times]) for k in ['tangent','live','free','host']],[8.73157,63.223963,8.7547225,21.9247645],1.e-6)
    assert np.median([r['total'] for r in times])==9401595364114432
    # Independently refit one replication dataset per family and check shot generation.
    for i,(name,d,b) in enumerate(truth.CASES):
        g=Grid(d,b);W=truth.continuous_weights(name,g);r=rows[96*i+76]
        X=truth.data(name,g,r['n'],r['seed']);s,b,_,_=st.pilots(g,X);v=l.norm(b)
        q=l.fit(g,X,eta=.25)
        H=lambda p:truth.assess(p,W)['H']
        eq(H(q),r['res']['live']);eq(H(rep.tangent(g,s,v)),r['res']['tangent'])
        eq(H(st.classical(g,X,'blend')),r['res']['blend'])
        rng=np.random.default_rng(r['seed']+321862)
        for ratio in (32768,131072):
            L=g.M*ratio;eq(np.mean([H(rng.multinomial(L,q)/L) for _ in range(6)]),r['res']['shot'+str(ratio)])
    print('All checks passed. 1,440 distinct dataset seeds including 336 reused. Six replication refits verified.')
if __name__=='__main__':check()
