"""Fresh draws, classical baselines, angle mapping, API and gate cross-checks."""
import numpy as np,study as sc, truth, fourth as m, droplet4 as api, tune4,eighth,verify4,rewrite as r
from experiment import average,comp
def run():
    old=sc.read('development.json');rows=sc.read('results4.json');twirl=sc.read('eighth.json')
    assert len({z['seed'] for z in old+rows})==len(rows)+len(old)==1152
    c=sc.read('choice4.json');assert c==tune4.report(np.load('dev4.npz'))
    assert sc.read('choice8.json')==eighth.choose(np.load('eighth_dev.npy'))
    assert c['strict']==api.T and c['short']==api.U and c['dephased']==api.P
    assert [v['seed'] for v in twirl]==[v['seed'] for v in rows]
    for v,w in zip(rows,twirl):
        v['res']['eighth']=w['res']['eighth']
        for k in ('strict','short','previous','gradient','eighth','dephased','cubic','dual'):
            v['res'][k+'_sq']=v['res'][k]**2
        assert abs(v['res']['even']-v['res']['eighth'])<1e-10
    for k in ('strict','short','eighth','gradient','previous','cubic','dual','dephased'):
        print('squared risk',k,average(rows,k+'_sq'),comp(rows,'strict_sq',k+'_sq'))
    for name,d,b in truth.CASES:
        g=m.Grid(d,b);weights=np.load('weights_'+name+'.npy')
        assert np.max(abs(weights-truth.continuous_weights(name,g)))<1e-10
        z=[v for v in rows if v['case']==name]
        print(name,'squared difference against cubic',sc.interval(z,'strict_sq','cubic_sq'))
        for v in z[::48]:
            X=truth.data(name,g,v['n'],v['seed']);f=api.fit(X,b)
            for k in ('strict','short','matched','block','dephased','short_tuned','block_tuned','proxy','shortproxy','eighth'):
                q=f.law(k)
                key='dephased' if k.endswith('_tuned') else k
                assert abs(truth.assess(q,weights)['H']-v['res'][key])<1.e-9
            assert max(abs(r.law(g,f.f.s,f.f.spec(api.T))-f.law()))<1.e-11
            assert abs(sum(f.from_counts({'0':100,1:4}))-1)<1.e-12
            assert len(f.query(X[:42],q))==42
    g=m.Grid(2,2);f=api.fit(truth.data('curve',g,96,439901),2)
    for mode in ('strict','short','eighth','matched','block','block_tuned','short_tuned','dephased'):
        z=sum(w*verify4.execute(text,g.m,g.d,not mode.startswith('short')) for w,text in f.programs(mode))
        assert max(abs(z-f.law(mode)))<1.e-11
    print('All calibration, truth, input, readout and API checks passed.')
if __name__=='__main__':run()
