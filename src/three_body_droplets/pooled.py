"""All three addresses per shot, preserving correlations within each triple."""
import numpy as np,study as sc,truth,triad,joint
from roots import Grid

def job(pair):
    i,k=pair;name,d,b=truth.CASES[i];g=Grid(d,b);W=truth.continuous_weights(name,g)
    rows=sc.read('test_sample.json')[96*i+k:96*i+k+12];out=[]
    for r in rows:
        X=truth.data(name,g,r['n'],r['seed']);c=triad.learn(g,X)
        y=c.core();T=joint.Prefix(c.basis,y)
        rng=np.random.default_rng(r['seed']+15102)
        scores=[];single=[];shots=4096
        for _ in range(3):
            z=T.draw(shots,rng);assert z.shape==(shots,3)
            counts=np.bincount(z.ravel(),minlength=g.M)
            assert counts.sum()==3*shots
            scores.append(truth.assess(counts/(3*shots),W)['H'])
            a=z[np.arange(shots),rng.integers(0,3,size=shots)]
            single.append(truth.assess(np.bincount(a,minlength=g.M)/shots,W)['H'])
        q=c.read(c.reduced(y).mean(0));h=truth.assess(q,W)['H']
        assert abs(h-r['res']['three'])<1.e-9
        rr=dict(pooled=np.mean(scores),one=np.mean(single),three=h,prior_tangent=r['res']['prior_tangent'])
        # Bound holds with exact target integrals. Normalize quadrature vectors if required.
        a=W.mean(0);assert np.linalg.norm(a)<1+1.e-10
        for ratio in (8192,32768,131072):
            rr['lower'+str(ratio)]=h-(2-h*h)/(8*ratio*g.M*h)
        out.append(dict(case=name,n=r['n'],seed=r['seed'],res=rr))
    return out
def report(rows):
    print('4096 whole shots per run, three runs per dataset. Other budgets are expected-H lower bounds.')
    for k in rows[0]['res']:
        print(k,'mean %.11f'%np.mean([r['res'][k] for r in rows]),'minus prior gradient',sc.interval(rows,k,'prior_tangent'))
    print('mean allowable reduction at 32768 shots/cell',sc.interval(rows,'three','lower32768')[0])
if __name__=='__main__':
    sc.run(job,[(i,k) for i in range(6) for k in range(0,96,12)],'pooled.json',report)
