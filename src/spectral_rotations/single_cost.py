"""Separate timing of the one-register simplification, with paired CPU comparator."""
from clock_spin import *
def bench_single(r,g):
    Qgen=np.random.default_rng(51550+r['seed']);X,_=trials.sample(r['case'],g,r['n'],r['seed'])
    t=evaluate.config()['phase'];Q=Qgen.random((1024,g.d));f=rot.fit(X,g.bits);k=f.k
    L=g.M*4096;counts=Qgen.multinomial(L,f.phase(t))
    measures={'classical':[],'single':[]}
    for i in range(8):
        for key in Qgen.permutation(['classical','single']):
            gates=None;start=time.perf_counter_ns()
            p=turns.source(g,X)[2]
            if key=='classical':q=rot.Spectrum(p,k).phase(t)
            else:
                gates=strict_gate.ops(p,k,t,'single')
                q=counts/counts.sum()
            y=model.query(g,q,Q)
            dt=(time.perf_counter_ns()-start)*1.e-6
            if i:measures[key].append(dt)
            assert len(y)==1024
    inv=strict_gate.inventory(f.phase_program(t,'single'))
    assert inv['cx_equiv']==g.M-2+((1<<k)*((1<<k)-1) if k>1 else 0)+(1<<k)-2
    return dict(seed=r['seed'],case=r['case'],n=r['n'],ms=measures,inv=inv)
if __name__=='__main__':
    if '--read' in sys.argv:rows=study.read('single_cost.json')
    else:
        w=study.read('spin_results.json')
        rows=[bench_single(next(r for r in w if r['n']==n and r['case']==c),rot.many.Grid(d,b)) for c,d,b in trials.CASES for n in truth.SIZES]
    for stress in (False,True):
        z=[r for r in rows if r['case'].startswith('sign')==stress]
        print('classical, compiled single-copy host, stress=',stress,*[np.median([np.median(r['ms'][key]) for r in z]) for key in ('classical','single')])
    if '--save' in sys.argv:Path('single_cost.json').write_text(json.dumps(rows))
