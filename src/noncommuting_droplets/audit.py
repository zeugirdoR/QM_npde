"""Recompute fitted and randomized gate identities and check statistical pairing."""
from collections import Counter
import numpy as np,study as sc,truth,turns as t,estimator as est,phase,experiment as ex,refine,tune,pulse_gate,device
from roots import Grid
from scipy.stats import t as student
from pathlib import Path
import gate_checks
def main():
    rows=sc.read('results.json');sig=sc.read('signals.json');dev=sc.read('final_test.json')
    assert len(rows)==576 and len(sig)==1152 and len(dev)==576
    assert len({r['seed'] for r in rows+sig+dev})==2304
    assert [r['seed'] for r in rows]==[r['seed'] for r in sc.read('order_effect.json')]
    cfg=sc.read('refine.json');assert cfg['primary']=='adaptive'
    rdev=np.load('refine.npz')
    for k,v in refine.grid().items():
        chosen=v[rdev[k].mean(0).argmin()]
        assert list(chosen)==cfg[k]
    assert tuple(cfg['adaptive'])==est.PAIR and tuple(cfg['deph'])==est.DEPH
    assert tuple(cfg['fixed'])==est.FIXED and tuple(cfg['single'])==est.SINGLE
    coarse=np.load('tune.npz')
    for key,(kappa,theta) in [('loop',(.25,.75)),('tilted',(1.,.75))]:
        i,j=np.unravel_index(coarse[key].argmin(),coarse[key].shape)
        assert tune.K[i]==kappa and tune.LP[j]==theta
    print('Dataset seeds disjoint; both rounds of development record correct choices')
    for r in rows:
        for k in ('gradient','dephased','coherent'):r['res'][k+'2']=r['res'][k]**2
    for a,b in [('coherent','dephased'),('coherent','gradient'),('coherent2','gradient2'),('coherent','echo'),('coherent','shrink')]:
        x=np.array([r['res'][a]-r['res'][b] for r in rows]).reshape(12,48)
        v=x.var(1,ddof=1)/48
        half=student.ppf(.975,47*v.sum()**2/sum(v**2))*np.sqrt(v.sum())/12
        bounds=np.array([x.mean(),x.mean()-half,x.mean()+half])
        np.testing.assert_allclose(bounds,sc.interval(rows,a,b),atol=1.e-13)
        print(a,'minus',b,bounds)
    for r in sc.read('parts.json'):
        h2=np.mean([s['res'][r['method']]**2 for s in rows if s['n']==r['n'] and s['case']==r['case']])
        assert abs(h2-r['noise']-r['bias']-r['grid'])<1.e-11
    for k in ('comm','convex_gap','majorization','order','interference'):
        print(k,'count above 1e-10, 1e-8 and 1e-6',*[sum(r['info'][k]>v for r in rows) for v in (1.e-10,1.e-8,1.e-6)])
    for a in (16,256,1024,4096,16384,65536):
        print(a,'coherent minus dephased',sc.interval(rows,'coherent'+str(a),'dephased'+str(a)),'coherent minus exact gradient',sc.interval(rows,'coherent'+str(a),'gradient'))
    for i,r in enumerate(sc.read('timing.json')):
        name,d,bits=truth.CASES[i//2];g=Grid(d,bits)
        assert r['seed']==rows[48*i]['seed']
        f=est.learn(truth.data(name,g,r['n'],r['seed']),bits);C=f.C
        for key,spec in (('qhost',f.spec('coherent')),('dhost',([('P',.75),('Q',.5)],0.,(1,)))):
            gates=pulse_gate.ops(g,C.p,C.wp,C.fq,*spec)
            assert Counter(k[0] for k in gates)==r['inventory'][key]
    print('All 12 timed coherent and dephased inventories agree')
    rng=np.random.default_rng(719641);errs={}
    def match(k,x,y):
        e=max(abs(np.ravel(x-y)));errs[k]=max(errs.get(k,0.),e)
        assert e<1.e-10,(k,e)
    for g in (Grid(2,2),Grid(1,5),Grid(3,2)):
        for i in range(10):
            p=rng.dirichlet(np.full(g.M,.5))
            P=rng.random(g.M)<.5;Q=rng.random(g.M)<.33;Q=Q|Q[t.partner(g)]
            P[0]=Q[0]=False
            C=t.Plan(g,p,P,Q,np.sqrt(p))
            A=gate_checks.projectors(g,P,Q)
            x,u,v,z,w=C.info()
            match('dense commutator',w-z,(A['P']@A['Q']-A['Q']@A['P'])@x)
            a,b,alpha=rng.uniform(-np.pi,np.pi,3)
            d,R,_=phase.profile(C.info(),C.target,a,b,False)
            for forward in [True,False]:
                seq=[('P',a),('Q',b)][::1 if forward else -1]
                q=C.law(seq,alpha);dep=C.law(seq,alpha,(1,))
                V,weights=C.paths(seq)
                match('reflection mixture',dep,weights@V)
                r=2*np.cos(alpha)*np.sin(a)*np.sin(b)*(u*v-x*(z if forward else w))
                match('probability identity',q-dep,r)
                target=gate_checks.dense(g,p,P,Q,seq,alpha,())
                match('complex propagation',np.ravel(target),C.evolve(seq,alpha).ravel())
                ss=pulse_gate.qasm(g,p,P,Q,seq,alpha,(1,))
                Pr,_=device.simulate(ss);match('dephased gate list',Pr,dep)
            seq=C.loop(.75)
            match('Y conserved',C.law(seq),np.sum(abs(C.evolve(seq))**2,(0,1)))
            V,weights=C.paths(seq);match('four-pulse full dephasing',C.law(seq,dephase=(1,2,3)),weights@V)
            C0=t.Plan(g,p,P,np.zeros_like(Q),C.target)
            match('commuting cancellation',p,C0.law(C0.loop(.75)))
    print('Additional random checks',errs)
    learned=sc.read('example.json');f=est.learn(truth.data('chain',Grid(2,2),128,90197),2)
    for mode in ('coherent','dephased','reverse'):
        text=Path('overlap_'+mode+'.qasm').read_text()
        assert text==f.qasm(mode)
        match('learned gate list',device.simulate(text)[0],np.array(learned['ideal'][mode]))
    cnt=np.random.default_rng(739).multinomial(1_000_000,f.law())
    y=f.from_counts({format(i,'04b'):int(x) for i,x in enumerate(cnt)})
    assert np.array_equal(y,cnt/1.e6)
    print('Learned OpenQASM, count decoding and independent simulation passed')
if __name__=='__main__':main()
