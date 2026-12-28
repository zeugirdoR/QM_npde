"""Independent checks of controls, records, aggregate statistics, shot certificate and timings."""
from pathlib import Path
import numpy as np
from scipy.linalg import expm
from scipy.stats import t
from roots import Grid
import triad,study,truth,test_sample,compare,tri_check as tc
def close(x,y,atol=1.e-9):np.testing.assert_allclose(x,y,rtol=0,atol=atol)
def controls():
    rng=np.random.default_rng(183876);err=[]
    for g in (Grid(1,1),Grid(1,2),Grid(2,1)):
        D=g.M;I=np.eye(D)
        for case in range(3):
            s,b=[tc.unit(rng.random(D)) for _ in range(2)]
            C=triad.Circuit(g,s,b);C.compress()
            parts=[]
            for a,p,q,u,v,t0 in C.pulses(.375):
                A=np.outer(p,q)-np.outer(q,p)
                B=np.outer(u,u)-I/D;E=np.outer(v,v)-I/D
                m=s@B@s;n=s@E@s
                def term(R,S):
                    H=[R,S];H.insert(a,A)
                    return tc.tensor(H)
                parts.append(t0*(n*term(B,I)+m*term(I,E)-m*n*term(I,I)))
            y=tc.tensor([s,s,s])
            for K in parts:y=expm(K)@y
            z=compare.two_core(C)
            q=np.einsum('ijk,ai,bj,ck->abc',z,C.basis,C.basis,C.basis,optimize=True)
            err.append(np.max(abs(q.ravel()-y)))
    print('Matched two-body, independent dense checks',len(err),'max error',max(err))
    assert max(err)<1.e-10
def paired(rows,k,l):
    v=np.array([r['res'][k]-r['res'][l] for r in rows]).reshape(12,48)
    u=v.var(1,ddof=1)/(48*144);df=47*u.sum()**2/(u@u)
    d=t.ppf(.975,df)*np.sqrt(u.sum())
    out=[v.mean(),v.mean()-d,v.mean()+d]
    close(out,study.interval(rows,k,l),1.e-13)
    print(k,'minus',l,'millionths',np.round(1.e6*np.array(out),5),'wins',sum(v.ravel()<0))
def run():
    load=lambda k:study.read(k+'.json')
    old,dev,rows,pair,pooled,bd,tm=map(load,('replication','dev','test_sample','compare','pooled','bounds','timing'))
    seeds=lambda z:[r['seed'] for r in z]
    assert seeds(old)==seeds(dev) and len(old)==len(rows)==576
    assert len(set(seeds(dev+rows)))==1152 and seeds(rows)==seeds(pair)==seeds(pooled)==seeds(bd)
    assert seeds(rows[::48])==seeds(tm)
    for k,v in {'three':.375,'linear':.375,'local':.375,'oldgrad':.375,'blend':.25}.items():assert study.best(dev,k)==v
    for k,v in {'pilot':.1758801154,'three':.1757648650,'blend':.1757061657,'prior_tangent':.175697078,'prior_frozen':.1756951075,'shot32768':.1757984577}.items():
        close(np.mean([r['res'][k] for r in rows]),v)
    for k in ('pilot','product','blend','prior_tangent','prior_frozen'):paired(rows,'three',k)
    paired(pair,'three','two')
    for u,v in zip(rows,pair):close(u['res']['three'],v['res']['three'])
    for r in rows:assert 0<=min(r['res'].values())<=max(r['res'].values())<=1.
    a,b,c=[np.mean([r['res'][k] for r in bd]) for k in ['h','support192','C192']]
    assert b>a>np.mean([r['gradient'] for r in bd]) and c>np.mean([r['A'] for r in bd])
    assert np.mean([(r['res']['C_D']-r['A'])/(256 if r['case']=='curve' else 4096) for r in bd])>0
    assert all(x['gates']==sum(x['inventory'].values()) and x['total']==x['shots']*x['gates'] for x in tm)
    close([np.median([np.median(x['times'][k]) for x in tm]) for k in ['blend','prior_tangent','three','free','host']],[7.662299,7.8486665,14.0385805,7.801549,123.9967485],1.e-6)
    for i,(name,d,k) in enumerate(truth.CASES):
        r=rows[i*96+67];g=Grid(d,k);w=truth.continuous_weights(name,g)
        z=test_sample.trial(g,name,r['n'],r['seed'],w)
        for key,value in z['res'].items():close(value,r['res'][key])
    print('Checked 576 development and 576 fresh records, resource counts, shot bounds and six fresh refits.')
if __name__=='__main__':controls();run()
