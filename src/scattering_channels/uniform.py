"""A direct upper bound against the uniform truth from empirical pair differences."""
import numpy as np,json,math,paths,tensor,channels as ch,check
from roots import Grid
from pathlib import Path
def bound(x,B,t):
    N,d=x.shape;h=ch.local(B,t)[:,0]**2
    # Pointwise lower bound on the density from AM-GM, with per-axis minimization.
    if h.min()==0:low=0.
    else:
        low=math.exp(sum(np.log(B*h[(np.arange(B)[:,None]-x[:,j])%B]).mean(1).min() for j in range(d)))
    g=B*np.fft.ifft(abs(np.fft.fft(h))**2).real
    mat=np.ones((N,N))
    for j in range(d):mat*=g[(x[:,j,None]-x[None,:,j])%B]
    chi=max(0.,mat.mean()-1)
    return low,chi,math.sqrt(chi/2)/(1+math.sqrt(low))
def run():
    rng=np.random.default_rng(412)
    for d in (2,3,4):
        grid=Grid(d,2);x=rng.integers(4,size=(100,d));n=grid.counts((x+.5)/4)
        for t in (.015625,.25,1.):
            b,z,u=bound(x,4,t);q=ch.convolve(ch.empirical(grid,n),ch.transfer(grid,t))
            assert min(q)*grid.M>=b-1.e-9 and abs(grid.M*(q@q)-1.-z)<1.e-10
            assert check.h(q,np.full(grid.M,1/grid.M))<=u+1.e-9
    result=[]
    for d in (16,32,48):
        rng=np.random.default_rng(130241+d);x=rng.integers(4,size=(1024,d))
        t,ops=paths.sparse_fit(x,4);lo,z,u=bound(x,4,t)
        A,b,_=tensor.fit(d,ops,32)
        a=np.array([1.])
        for site in A:a=a@site[:,0,:]
        amp=math.sqrt(max(0.,1-abs(a.item())))
        rec=dict(d=d,t=t,min_relative_density=lo,chi2=z,base_H_upper=u,sim_H_bound=b,root_to_base_bound=amp,full_H_upper=u+b+amp)
        print(rec,flush=True);result.append(rec)
    Path('uniform.json').write_text(json.dumps(result,indent=1))
if __name__=='__main__':run()
