"""Independent aggregate and row checks on saved benchmark records."""
import json
from pathlib import Path
from collections import Counter
import numpy as np
from scipy.stats import t
import experiment as ex, truth
from roots import Grid
def load(k):return json.loads(Path(k+'.json').read_text())
def check(a,b,tol=5.1e-10):np.testing.assert_allclose(a,b,rtol=0.,atol=tol)
def summarize(rows,a,b):
    diff=np.array([r['res'][a]-r['res'][b] for r in rows])
    g=diff.reshape((-1,24));v=g.var(1,ddof=1)/24/len(g)**2
    df=v.sum()**2/(v@v/23)
    err=t.ppf(.975,df)*np.sqrt(v.sum())
    result=[diff.mean(),diff.mean()-err,diff.mean()+err]
    check(result,ex.interval(rows,a,b),1.e-13)
    print(a,'minus',b,'in millionths',np.round(np.array(result)*1.e6,3),
          'wins',sum(diff<0),'losses',sum(diff>0))
    return result
def main():
    ref,new=load('matched'),load('fresh')
    old=load('stress')
    assert [r['seed'] for r in ref]==[r['seed'] for r in old]
    assert all(abs(r['res']['fixed']-s['res']['old'])<1.e-9 for r,s in zip(old,ref))
    assert len(set(r['seed'] for r in ref+new))==672
    assert not set(r['seed'] for r in new).intersection(r['seed'] for r in old+load('first')+load('second'))
    for rows in [ref,new]:
        assert len(rows)==336
        assert Counter((r['case'],r['n']) for r in rows)==Counter({(k,n):24 for k,d,b in ex.CASES for n in truth.SIZES})
        assert all(0<=x<=1 for r in rows for x in r['res'].values())
    r=new[:288]
    for key,value in {'root':.1756524027,'old':.1755875746,'device':.1755047403,'blend':.1754979440,
                      'shot32768':.1755381300,'shot131072':.1755144255,'nz':.1756342578}.items():
        check(np.mean([x['res'][key] for x in r]),value)
    assert min(x['info']['drop'] for x in r)>0
    assert summarize(r,'device','root')[2]<0 and summarize(r,'device','old')[2]<0
    a=summarize(r,'device','blend');assert a[1]<0<a[2]
    assert summarize(r,'shot32768','blend')[1]>0
    assert sum(x['res']['shot32768']>x['res']['blend'] for x in r)==188
    summarize(ref[:288],'device','blend');summarize(new[288:],'device','blend')
    st=load('same_target')
    assert [x['seed'] for x in st]==[x['seed'] for x in r]
    assert summarize(st,'device','single_normalized')[2]<0<summarize(st,'nz','single_normalized')[1]
    E=load('equal')[:288]
    assert [x['seed'] for x in E]==[x['seed'] for x in r]
    cert=np.mean([x['res']['equal']-x['res']['blend']-x['bound'] for x in E])
    assert cert>9.6e-6
    print('Lower endpoint for true equal-cost minus blend on these inputs',cert)
    T=load('timing')
    assert [x['seed'] for x in T]==[x['seed'] for x in r[::24]]
    assert all(x['shots']*x['gates']==x['work'] and x['gates']==sum(x['inventory']['counts'].values()) for x in T)
    assert np.median([x['work'] for x in T])==191894709600256
    check([np.median([np.median(x['times'][k]) for x in T]) for k in ('root','blend','simulation','free_compile','host')],
          [1.6736415,8.1975485,12.0677875,8.524058,1572.931814],1.e-7)
    w=load('witness')
    check(w['sector_transfer']['odd'],.1558679954)
    assert w['sector_transfer']['inv']==w['sector_echo']['inv'] and w['sector_echo']['odd']<1.e-13
    assert sum(w['sector_density']['counts'])==524288
    for k,(case,d,b) in enumerate(ex.CASES):
        row=new[48*k+37];g=Grid(d,b)
        X=(ex.two(g,row['n'],row['seed']) if case=='harmonics' else truth.data(case,g,row['n'],row['seed']))
        q,info=ex.fit_all(g,X)
        weights=(ex.weights(g) if case=='harmonics' else truth.continuous_weights(case,g))
        for key,p in q.items():check(truth.assess(p,weights)['H'],row['res'][key])
    print('672 records checked. One full refit per fresh family reproduced.')
if __name__=='__main__':main()
