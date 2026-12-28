"""A 4-by-4 physical contrast and a complete small classical/quantum controller run."""
import numpy as np,json
from pathlib import Path
import model as m,pair_gates as pg,runtime,device,truth
from roots import Grid
def test():
    g=Grid(2,2);D=g.M;i=np.arange(D);L=np.cos(2*np.pi*(i%4)/4).round(12);H=(-1.)**(i//4)
    train=((5+4*L)*(4+3*H))**2;v=((6+5*L)*(10+H))**2
    s=np.sqrt(train/train.sum());h=v/v.sum()
    P,mag=m.planes(g,s,h)
    a=m.laws(g,s,P);idx=m.optimum(m.val(a,h));print('steepest descent',mag,'planes',len(P),'step',m.STEPS[idx])
    e=m.Engine(g,s)
    out={'counts':train.tolist(),'validation':v.tolist(),'steps':m.STEPS.tolist(),'scores':m.val(a,h).tolist()}
    z=pg.decode(g,np.arange(D*D))
    for name,t in [('identity',0.),('quarter',.25),('selected',m.STEPS[idx]),('reversed',-m.STEPS[idx])]:
        rot=m.rotation(P,t);code=pg.compile(g,s,rot);Path('cross_'+name+'.qasm').write_text(code)
        probs,state=device.simulate(code);assert max(state)<D*D
        q=np.bincount(z,weights=probs,minlength=D)
        assert max(abs(q-e.evaluate(rot)))<1.e-10
        T=m.dense(g,s,rot)
        assert max(abs(probs-abs(T.T.ravel())**2))<1.e-10
        inv=pg.gatecounts(code);r=np.linalg.svd(T,compute_uv=False)
        vals=dict(t=float(t),low=float(L@q),high=float(H@q),score=float(m.val(q,h)),tail=float(probs[D:].sum()),rank=int(np.sum(r>1.e-12)),wires=inv['wires'],gates=sum(inv['counts'].values()))
        print(name,vals);vals['q']=q.tolist();out[name]=vals
    Path('witness.json').write_text(json.dumps(out,indent=2))
    assert out['selected']['score']<out['identity']['score']
    rng=np.random.default_rng(374135)
    count=0
    for grid in (Grid(1,3),Grid(2,2),Grid(3,2),Grid(2,4)):
        for j in range(3):
            s=rng.random(grid.M);s/=np.linalg.norm(s)
            P,_=m.planes(grid,s,rng.dirichlet(np.ones(grid.M)))
            for t,code in zip(m.STEPS[1:],runtime.programs(grid,s,P)):
                assert code==pg.compile(grid,s,m.rotation(P,t));count+=1
    print('template exact QASM checks',count)
    X=truth.data('curve',g,2048,39741);records=[]
    def backend(code,n):
        p,state=device.simulate(code);assert max(state)<g.M**2
        records.append(n)
        return rng.choice(len(p),size=n,p=p/p.sum())
    prob,j=m.fit(g,X,backend,base='half')
    print('learner',j,'shots',sum(records),'sum',prob.sum())
    assert abs(prob.sum()-1)<1.e-11 and len(records)>=5
def learned():
    import pulse
    g=Grid(2,2);X=truth.data('mixture',g,2048,39741)
    rng=np.random.default_rng(87623)
    target=pulse.fit(g,X)
    def backend(code,n):
        Path('cross_density.qasm').write_text(code)
        p,psi=device.simulate(code);assert max(psi)<g.M**2
        ids=pg.decode(g,np.arange(len(p)))
        exact=np.bincount(ids,weights=p,minlength=g.M)
        assert max(abs(target-exact))<1.e-11
        print('learned density gate check',pg.gatecounts(code),'law error',max(abs(target-exact)),'L',n)
        out=np.bincount(ids,weights=rng.multinomial(n,p/p.sum()),minlength=g.M).astype(np.int64)
        Path('learned.json').write_text(json.dumps(dict(seed=39741,N=2048,law='mixture',mass=exact.tolist(),counts=out.tolist()),indent=2))
        return out
    prob=pulse.fit(g,X,backend)
    assert abs(sum(prob)-1)<1.e-11
if __name__=='__main__':test();learned()
