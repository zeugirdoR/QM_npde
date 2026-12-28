from pathlib import Path
import numpy as np,sys,json
from collections import Counter
import study as sc,truth,api,fresh,device,rewrite_gate,timing,experiment,tune,refine,depth
def audit(save):
    main=sc.read('results.json');initial=sc.read('development.json');test=sc.read('fresh.json');stress=sc.read('depth.json')
    sets=[initial,main,stress,test]
    assert len({r['seed'] for z in sets for r in z})==sum(map(len,sets))
    assert {k:list(v) for k,v in api.ANGLE.items()}==sc.read('choice.json')
    assert tune.pick(np.load('coarse.npy'))==sc.read('coarse.json')
    assert refine.report(np.load('refined.npz'))==sc.read('choice.json')
    xx={r['seed']:r for r in sc.read('cubic.json')}
    for x in main:x['res']['cubic']=xx[x['seed']]['res']['cubic']
    for k in ('coherent','coherent16384','coherent65536'):print(k,'vs cubic',experiment.comp(main,k,'cubic'))
    for name,d,b in truth.CASES:
        z=[x for x in main if x['case']!=name];print('exclude',name,'vs dephased',sc.interval(z,'coherent','dephased'))
        g=truth.Grid(d,b);w=np.load('weights_'+name+'.npy')
        for n in truth.SIZES:
            x=next(x for x in main if x['case']==name and x['n']==n)
            X=truth.data(name,g,n,x['seed']);model=api.learn(X,b)
            for k in ('coherent','cubic','dephased','matched','shrink','independent','reverse'):
                assert abs(truth.assess(model.law(k),w)['H']-x['res'][k])<1e-10
            assert abs(sum(model.from_counts({'0':5,1:8}))-1)<1e-12
    for x in test[::48]:
        g,p,X=fresh.source(x['case'],x['n'],x['seed']);fit=api.learn(X,2,laps=x['n']//256)
        for k in ('coherent','matched','dephased','shrink'):
            assert abs(experiment.H(p,fit.law(k))-x['res']['action' if k=='coherent' else k])<1e-10
    x=next(z for z in test if z['case']=='rough' and z['n']==4096)
    g,p,X=fresh.source(x['case'],x['n'],x['seed']);fit=api.learn(X,2,laps=16)
    meta=dict(seed=x['seed'],case=x['case'],n=x['n'],d=g.d,bits=g.bits,laps=16,programs={})
    for mode in ('coherent','dephased'):
        specs=fit.config(mode)
        text,ops=rewrite_gate.compile_circuit(g,fit.fit.s**2,specs,mode=='dephased')
        path=Path('long96_'+mode+'.qasm')
        if save:path.write_text(text)
        assert path.read_text()==text and fit.qasm(mode)==text
        q=fit.law(mode)
        err=None
        if mode=='coherent':
            p0,_=device.simulate(text);err=float(max(abs(p0-q)));assert err<1e-10
        meta['programs'][mode]=dict(expected=q.tolist(),maxerr=err,gates=dict(Counter(x[0] for x in ops)),depth=timing.wiredepth(ops))
        print(mode,'96 pulses',len(ops),timing.wiredepth(ops),err)
    if save:Path('long96.json').write_text(json.dumps(meta,indent=2))
    print('Fresh samples, calibration, API scores, counts and deep program verified.')
if __name__=='__main__':audit('--save' in sys.argv)
