"""Independent checks on the suffix channel and axis dependence."""
from summaries import *
from itertools import product
def exhaustive(K,g,p):
    # Enumerate both reset outputs and both input bits, retaining associated probabilities.
    v=np.ones(1<<K,dtype=complex)*2.**(-K/2)
    states=[(v,1.)]
    for t,(W,E,r) in enumerate(plan(K,g)):
        pts=[]
        for v,w in states:
            for b,prob in ((0,1-p),(1,p)):
                col=v.reshape((-1,2)).T if t%2 else v.reshape((2,-1))
                kets=[(v,(1-r)*prob*w)]
                for j in (0,1):
                    weight=np.vdot(col[j],col[j]).real
                    if weight<1.e-16:continue
                    psi=np.outer(reset_vector(b,t),col[j]/sqrt(weight))
                    kets.append(((psi.T if t%2 else psi).ravel(),w*prob*r*weight))
                for z,s in kets:
                    z=z.copy()
                    for q,mat in enumerate(W[b]):
                        T=z.reshape(1<<q,2,-1);T[:]=mat@T
                    for q,ph in enumerate(E):
                        z.reshape(1<<q,4,-1)[:]*=ph[:,None]
                    pts.append((z,s))
        states=pts
    assert abs(sum(w for _,w in states)-1)<1e-11
    return sum(float(((abs(Uread@v.reshape(-1,2).T)**2).sum(axis=1)@[1.,-1.]))*w for v,w in states)
def checks():
    err=0
    for k in (2,4):
        for g in (.25,1.):
            for p in (.2,.8):err=max(err,abs(exhaustive(k,g,p)-suffix(k,g,p,k,pure=True)))
    print('Exhaustive trace-preserving branch sum versus direct density map, maximum error',err)
    assert err<1e-11
    print('width scale, largest empirical quadrature contrast across axes, center, right and uniformly random site, and center simultaneous radius estimate')
    for row in json.loads(Path('records.json').read_text())['cases']:
        z=np.array([[np.array(v['exact'])+1j*np.asarray(v['orthogonal']) for v in pair] for pair in row['rows']])
        n=len(z);d=z[:,1]-z[:,0]
        # Approximate simultaneous 95% Bonferroni radius for both center coordinates, 127 df.
        from scipy.stats import t
        radius=t.ppf(1-.05/4,n-1)*np.std(d[:,0],ddof=1)/sqrt(n)
        print(row['K'],row['gain'],abs(d.mean(axis=0)),radius)
if __name__=='__main__':checks()
