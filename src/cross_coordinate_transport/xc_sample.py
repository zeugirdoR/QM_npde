"""Exact shallow echo sampler on large grids using at most bond 16. No table is built."""
from xc_rank import *
import time
def sampler(x,y,m,b,a,kappa,u,phi,L=2,cap=None,t=None):
    if t is None:t=schedule(m,b,a,kappa,u,L)
    if cap is None:
        if L!=2:raise ValueError('Supply a bond cap explicitly for the deep circuit')
        cap=16
    return MPS(2*m,label(x,y,m,b),cap).evolve(t,phi)
def read(state,m,b,rng):
    z=state.draw(rng)
    return sum(((z>>(2*k))&1)<<j for k,j in enumerate(order(m,b)))
def brute_probability(state,z):
    # Test the normalized readout recurrence by evaluating it at a given full configuration.
    sites=state.tensors if state.left else [v.transpose(2,1,0) for v in reversed(state.tensors)]
    amp=np.ones(1);mass=1.
    for i,t in enumerate(sites):
        bit=(z>>(i if state.left else len(sites)-1-i))&1
        v=(amp@t.reshape(t.shape[0],-1)).reshape(2,t.shape[2])
        p=np.sum(abs(v)**2,axis=1)
        if p[bit]<1.e-30:return 0.
        mass*=p[bit]/p.sum()
        amp=v[bit]/math.sqrt(p[bit])
    return mass
def validate():
    rng=np.random.default_rng(7509928);errs=[]
    for m in range(2,6):
        for phi in [math.pi,math.pi/2]:
            for x,y in [(0,(1<<m)-1),tuple(map(int,rng.integers(1<<m,size=2)))]:
                state=sampler(x,y,m,1,.8,1.,0.,phi)
                t=schedule(m,1,.8,1.,0.,2)
                ref=abs(dense(label(x,y,m,1),t,phi))**2
                p=np.asarray([brute_probability(state,i) for i in range(1<<(2*m))])
                assert abs(p.sum()-1.)<1.e-10
                errs.append(float(max(abs(ref-p))))
    assert max(errs)<2.e-12
    print('Readout path checks',len(errs),'maximum absolute probability error',max(errs))
def benchmark():
    rng=np.random.default_rng(918965113);rows=[]
    for m in [8,12,24,48,96,192]:
        t=schedule(m,1,.8,1.,0.,2)
        for label in ('opposite','uniform'):
            for phi in [math.pi,math.pi/2]:
                trials=[];bonds=[]
                for rep in range(9):
                    x=int.from_bytes(rng.bytes((m+7)//8),'little')%(1<<m)
                    y=((1<<m)-1)^x if label=='opposite' else int.from_bytes(rng.bytes((m+7)//8),'little')%(1<<m)
                    start=time.perf_counter_ns();state=sampler(x,y,m,1,.8,1.,0.,phi,t=t)
                    q=read(state,m,1,rng)
                    elapsed=(time.perf_counter_ns()-start)*1.e-6
                    assert q>=0 and q<(1<<m) and state.max_discard<1.e-20
                    if rep:trials.append(elapsed);bonds.append(state.max_bond)
                spec=dict(m=m,phi=phi,pairs=label,ms=float(np.median(trials)),max_bond=max(bonds),trials=trials)
                rows.append(spec);show(spec)
    return rows
def show(r):print('m%d phi%.3f %s median ms %.3f max exact bond %d'%(r['m'],r['phi'],r['pairs'],r['ms'],r['max_bond']),flush=True)
if __name__=='__main__':
    validate()
    path=Path(__file__).with_suffix('.json')
    if '--read' in sys.argv:
        for row in json.loads(path.read_text()):show(row)
    elif '--time' in sys.argv:
        rows=benchmark()
        if '--save' in sys.argv:path.write_text(json.dumps(rows,indent=1))
