"""Dense and compressed independent comparisons, gradients and rank."""
import numpy as np,live as l, model, sectors as st
from roots import Grid
def dense(g,s,b,eta=.125,rounds=2,frozen=False,masked=True,route=True):
    p=np.outer(s,s).astype(complex);y=p.copy();a=np.outer(b,s)
    for _ in range(rounds):
        r=p if frozen else y.copy()
        for h,w in l.shifts(g,masked):
            for sign in (1,-1):
                v=a+(sign*1j-1)*np.vdot(r,a)*r
                shape=(g.B,)*(2*g.d)
                v=np.roll(v.reshape(shape),h[::-1]*2,axis=tuple(range(2*g.d))).reshape(y.shape)
                y+=np.expm1(1j*sign*eta*w/2)*v*np.vdot(v,y)
    if route:
        d=s.copy();d[0]+=1;d=l.norm(d)
        y-=2*np.outer(y@d,d)
    return y
def run():
    rng=np.random.default_rng(57193)
    err=[];dev=[];ratios=[]
    for g in [Grid(1,2),Grid(2,1),Grid(2,2),Grid(3,2),Grid(1,5)]:
        for i in range(4):
            s=l.norm(rng.random(g.M));b=l.norm(rng.random(g.M))
            for rounds,frozen in [(1,False),(2,False),(2,True),(4,False),(6,False)]:
                opts=dict(rounds=rounds,eta=.36,frozen=frozen)
                z=l.vector(g,s,b,**opts);A,B=l.factors(g,s,b,z);q=l.fold(g,A,B)
                y=dense(g,s,b,**opts)
                err.append([np.max(abs(y-A.T@B)),np.max(abs(q-model.fold(g,y)))])
            h=1.e-5
            a=np.outer(b,s);y=np.outer(s,s)
            step=(dense(g,s,b,h,1,route=False)-dense(g,s,b,-h,1,route=False))/(2*h)
            ref=np.zeros_like(y)
            for shift,w in l.shifts(g):
                u=np.outer(l.move(g,s,shift),l.move(g,s,shift))
                v=np.outer(l.move(g,b,shift),l.move(g,s,shift))
                ref+=w*(b@s)*(v*np.vdot(u,y)-u*np.vdot(v,y))
            dev.append(np.max(abs(ref-step)))
            assert np.vdot(a,ref)>-1.e-12
    print('Dense checks',len(err),'max amplitude and probability errors',np.max(err,0))
    print('Central derivative checks',len(dev),'max error',max(dev))
    assert np.max(err)<1.e-10 and max(dev)<1.e-8
    g=Grid(2,3);s=l.norm(rng.random(g.M));b=l.norm(rng.random(g.M))
    for r in (1,2,3,4,6,8,10):
        z=l.vector(g,s,b,rounds=r,eta=.42);A,B=l.factors(g,s,b,z)
        sv=np.linalg.svd(A.T@B,compute_uv=False)
        print('rounds',r,'occupied shifts',len(A),'Schmidt rank at 1e-10, 1e-6',sum(sv>1.e-10),sum(sv>1.e-6),'tail past rank 6',np.linalg.norm(sv[6:]))
    for frozen in [False,True]:
        g=Grid(2,1);s=l.norm(np.array([7.,2,5,1]));b=l.norm(np.array([2.,4,1,8]))
        print('gate example',frozen,l.law(g,s,b,frozen=frozen))
if __name__=='__main__':run()
