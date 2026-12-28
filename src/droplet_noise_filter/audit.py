"""Independent alignment, classifier, pulse-equivalence, risk and resource checks."""
from pathlib import Path
from collections import Counter
import numpy as np,study as sc,echo as e,truth,estimator as est,device,echo_gate
from roots import Grid,fwht
from scipy.stats import t
def verify():
    allseeds=set()
    for path,count in [('holdout',576),('fresh',576),('shifted',576),('robust',576),('safe_phase',768),('weak',384),('final_test',576),('phase_test',768),('weak_test',384)]:
        rows=sc.read(path+'.json');seeds={r['seed'] for r in rows}
        assert len(seeds)==len(rows)==count and not allseeds.intersection(seeds)
        allseeds|=seeds
    print('Unique dataset seeds including development and stress tests',len(allseeds))
    dev=sc.read('guard.json')
    assert min([k for k in dev[0]['res'] if k.startswith('echo')],key=lambda k:sum(r['res'][k] for r in dev))=='echo(1.0, 0.625)'
    rows=sc.read('final_test.json');phase=sc.read('phase_test.json');parts=sc.read('final_parts.json')
    for key in ('gradient','dephased','root'):
        z=np.array([r['res']['coherent']-r['res'][key] for r in rows]).reshape(12,48)
        v=z.var(axis=1,ddof=1)/48
        h=t.ppf(.975,47*v.sum()**2/(v@v))*np.sqrt(v.sum())/12
        np.testing.assert_allclose(sc.interval(rows,'coherent',key),[z.mean(),z.mean()-h,z.mean()+h],atol=1.e-14)
    for r in parts:
        obs=[x['res'][r['method']]**2 for x in rows if r['case']==x['case'] and r['n']==x['n']]
        assert len(obs)==48 and abs(np.mean(obs)-r['noise']-r['bias']-r['grid'])<1.e-12
    print('Final jobs with nonempty masks',sum(bool(r['sh']) for r in rows))
    print('Largest phase-component change',max(abs(r['res']['coherent_'+k]-r['res']['gradient_'+k]) for r in phase for k in ('C','S')))
    print('Maximum change of true joint-mode mass law by learned symmetry, H',max(r['res']['loss'] for r in phase))
    assert max(r['res']['loss'] for r in phase)<1.e-12
    print('Coherent minus dephased on phase suite',sc.interval(phase,'coherent','dephased'))
    for k in ('noise','bias','grid'):
        av=lambda method:np.mean([v[k] for v in parts if v['method']==method])
        print(k,'coherent, gradient, percent decrease',av('coherent'),av('gradient'),100*(1-av('coherent')/av('gradient')))
    for n in truth.SIZES:
        z=[r for r in rows if r['case']=='joint' and r['n']==n]
        print('off-mode energy decrease',n,100*(1.-sum(r['diag']['coherent_noise'] for r in z)/sum(r['diag']['gradient_noise'] for r in z)))
    for rate in (16,256,1024,4096,16384):
        for r in rows:r['res']['skip']=r['res']['pool'+str(rate)] if r['sh'] else r['res']['gradient']
        print('Skip empty and pool',rate,np.mean([r['res']['skip'] for r in rows]),sc.interval(rows,'skip','gradient'))
    err=0.
    for i,row in enumerate(sc.read('timed.json')):
        assert row['seed']==rows[48*i]['seed']
        name,d,b=truth.CASES[i//2];g=Grid(d,b)
        X=truth.data(name,g,row['n'],row['seed'])
        f=est.learn(X,b);assert f.shifts==row['sh']
        for mode,inv in row['inventory'].items():
            mode='coherent' if mode=='skip' else mode
            if mode=='retuned':ops=echo_gate.ops(f.p,f.shifts,[np.pi]*len(f.shifts),'dephased')
            else:ops=echo_gate.ops(f.p,f.shifts,mode=mode)
            assert Counter(o[0] for o in ops)==inv
        # Sum orbit values directly from linear combinations of basis vectors.
        group=[0]
        for h in f.shifts:group+=list(x^h for x in group)
        assert len(set(group))==len(group)
        q=np.mean([f.p[np.arange(g.M)^h] for h in group],axis=0)
        err=max(err,max(abs(q-f.law())))
    print('Twelve gate inventories and independent orbit sum max error',err)
    assert err<1.e-12
    rng=np.random.default_rng(277188);retuned=0;mx=0
    for m in (2,3,4,5,6):
        for i in range(6):
            p=rng.dirichlet(np.ones(1<<m))
            sh=rng.integers(1,1<<m,size=2)
            a=rng.uniform(0,np.pi/2,2) if i else np.full(2,np.pi/2)
            b=2*np.arccos(np.sqrt(np.maximum(0.,np.cos(a))))
            if i==0:b[:]=np.pi
            z,_=device.simulate(echo_gate.qasm(p,sh,a))
            y,_=device.simulate(echo_gate.qasm(p,sh,b,'dephased'))
            mx=max(mx,max(abs(y-z)));retuned+=1
    print('Serialized retuned comparisons and maximum absolute error',retuned,mx)
    assert mx<1.e-12
    # Exhaustively compare frequency constraints to direct action for tiny grids.
    total=0
    for g in (Grid(2,2),Grid(1,3),Grid(3,1),Grid(2,3)):
        ix=np.arange(g.M)
        for k in ix:
            u=np.zeros(g.M,complex);u[k]=1.
            phase=np.fft.ifftn(u.reshape((g.B,)*g.d)).ravel()*g.M
            emp=(1+.6*phase.real)/g.M;emp/=emp.sum()
            constraints,_=e.fourier_guard(g,emp,100000)
            for h in ix:
                ok=all((h&row).bit_count()%2==0 for row in constraints)
                assert ok==(np.max(abs(phase[ix^h]-phase))<1.e-12);total+=1
    print('All exhaustive complex-character checks',total)
if __name__=='__main__':verify()
