"""Check all pooled shot budgets using two analytic lower bounds."""
import numpy as np,study as sc,triad,truth
from roots import Grid
def job(x):
    i,j=x;name,d,bits=truth.CASES[i];g=Grid(d,bits)
    W=truth.continuous_weights(name,g);a=W.mean(0)
    assert np.linalg.norm(a)<=1+1.e-10
    grid=np.array([16,32,64,96,128,192,256,384,512,1024,2048,4096,32768,65536])
    top=np.cumsum(np.sort(a*a)[::-1])
    support=np.sqrt(np.maximum(0,1-np.sqrt(top[np.minimum(g.M,3*grid)-1])))
    rows=sc.read('test_sample.json')[96*i+j:96*i+j+16];out=[]
    for r in rows:
        C=triad.learn(g,truth.data(name,g,r['n'],r['seed']));q=C.law()
        h=r['res']['three'];A=(2-h*h)/(8*h)
        exact=(a@a-(1-h*h)**2)/(8*h**3)
        u=a*np.sqrt(q)*np.maximum(1/3-q,0)/8
        mult=grid[:,None]
        coef=np.sum(u*mult/(2*mult*q+(1-q)),1)
        assert np.all(np.diff(coef)>=-1.e-14)
        out.append(dict(case=name,n=r['n'],seed=r['seed'],A=A,exact=exact,grid=grid.tolist(),support=support.tolist(),coef=coef.tolist(),h=h,gradient=r['res']['prior_tangent'],res=dict(h=h,C192=coef[5],support192=support[5],C_D=coef[list(grid).index(g.M)])))
    return out
def report(rows):
    h=np.mean([r['h'] for r in rows]);g=np.mean([r['gradient'] for r in rows])
    c=np.array([r['coef'] for r in rows]);support=np.array([r['support'] for r in rows])
    v=np.array([r['A'] for r in rows]);w=np.array([r['exact'] for r in rows])
    print('h, prior gradient, A loose and exact',h,g,v.mean(),w.mean())
    for j,L in enumerate(rows[0]['grid']):
        print(L,'mean support through L',support[:,j].mean(),'mean coefficient C(L)',c[:,j].mean(),'mean C(L)-A', (c[:,j]-v).mean())
    D=np.array([256 if x['case']=='curve' else 4096 for x in rows])
    per_cell=np.array([x['res']['C_D'] for x in rows])
    print('At one shot per cell, mean (C(D)-A)/D',np.mean((per_cell-v)/D))
    assert np.mean((per_cell-v)/D)>0 and support[:,5].mean()>h>g and c[:,5].mean()>v.mean()
def enumerate_small():
    # Any distribution over {0,1,2,3} cells labelled 1 in a binary triple.
    rng=np.random.default_rng(3415286);n=0;gap=[]
    for _ in range(160):
        w=rng.dirichlet([.6,.5,.5,.6]);p=w@np.arange(4)/3
        q=np.array([1-p,p]);a=np.sqrt(rng.dirichlet([1.,1.]))*rng.uniform(.6,1.)
        h=np.sqrt(1-a@np.sqrt(q));A=(2-h*h)/(8*h)
        x=np.array([1.])
        for L in range(1,41):
            x=np.convolve(x,w)
            v=np.arange(len(x))/(3*L)
            H=np.sqrt(np.maximum(0,1-a[0]*np.sqrt(1-v)-a[1]*np.sqrt(v)))
            C=np.sum(L*a*np.sqrt(q)*np.maximum(1/3-q,0)/(8*(2*L*q+1-q)))
            gap.append(x@H-h-(C-A)/L)
            n+=1
    print('Exact finite histogram enumeration cases and minimum slack',n,min(gap));assert min(gap)>-1.e-12
if __name__=='__main__':
    enumerate_small()
    sc.run(job,[(i,k) for i in range(6) for k in range(0,96,16)],'bounds.json',report)
