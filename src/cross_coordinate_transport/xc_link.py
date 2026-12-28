"""Independently compare the chain-oriented benchmark and marginal simulator."""
from xc_pooled import *
import xc

def check_bank():
    rng=np.random.default_rng(85190347)
    err=0.;num=0
    for d,b in [(2,2),(2,3),(3,2),(6,1)]:
        g=Grid(d,b);m=g.m
        for L in [2,2*m]:
            s=xc.Spec('cz',.71,.67,1.,L)
            h=xc.bank(g,s,{'cz','cs','deph'})
            t=schedule(m,b,s.a,s.k,s.u,L)
            for _ in range(9):
                x,y=map(int,rng.integers(g.M,size=2));z=label(x,y,m,b)
                for key,phi in [('cz',math.pi),('cs',math.pi/2),('deph',math.pi)]:
                    p=marginal(dense(z,t,phi,key=='deph'),m,b,key=='deph')
                    err=max(err,max(abs(p-h[key][x+g.M*y])));num+=1
    assert num==216 and err<2.e-12
    print('Main vs full-chain register A',num,err)
if __name__=='__main__':check_bank()
