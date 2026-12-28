"""Read-only checks of the bundled runs, including all 2,176 gate measurements."""
import hashlib,json
import numpy as np
from pathlib import Path
from roots import Grid
import bench,report,truth,estimator,pump,large,collective,verify
def read(name):return json.loads(Path(name).read_text())
def replay():
    demo=read('demo/fit.json'); data=np.load('demo/rows.npy')
    digest=hashlib.sha256();meter=np.random.default_rng(demo['seed_measure'])
    outcomes=demo['all_probabilities_and_bits'];i=0;S=demo['shots_per_split']
    def submit(program,shots):
        nonlocal i
        assert shots==1
        if i%S==0:assert Path('demo/split_%02d.qasm'%(i//S)).read_text()==program
        digest.update(program.encode())
        q=pump.simulate(program);p,b=outcomes[i]
        assert abs(p-q)<1.e-12 and int(meter.random()<q)==b
        i+=1;return [1-b,b]
    m=estimator.fit(data,1,'submit',S,demo['seed_tapes'],submit)
    assert i==len(outcomes)==demo['resources']['shots'] and m.resources==demo['resources']
    assert digest.hexdigest()==demo['qasm_sequence_sha256']
    assert [[k,t.tolist()] for k,t in m.factors]==demo['factors']
    assert abs(m.pdf(bench.cells(Grid(3,1))).mean()-1)<1.e-14
    print('All',i,'gate schedules, outcomes, selected rules and fitted probabilities agree.')
def main():
    verify.scalar();verify.gates_test();verify.connected();collective.run();replay()
    rows=report.read()
    assert len(list(report.groups(rows)))==8
    for (law,n),group in report.groups(rows):
        assert len(group)==32
        for r in group:
            x=r['stats']['shots']['resources']
            assert x['shots']==x['splits']*4096 and x['cycles']==4*x['shots'] and x['draws']==128*x['shots']
        r=group[0];g=Grid(r['d'],r['bits']);seed=r['seed']
        W=truth.continuous_weights(law,g);X=truth.data(law,g,n,seed);pts=bench.cells(g)
        for k in bench.KEYS:
            m=bench.fit(k,g,X,seed)
            h=truth.assess(m.pdf(pts)/g.M,W)['H']
            assert abs(h-r['stats'][k]['H'])<1.e-10,(law,n,k,h)
            if k=='shots':assert m.resources==r['stats'][k]['resources']
    refs={r['seed']:r for r in rows}
    sweep=read('sensitivity.json');assert len(sweep)==64
    for r in sweep:assert abs(r['results']['s4096']['H']-refs[r['seed']]['stats']['shots']['H'])<1.e-12
    ext=read('large.json');assert len(ext)==16
    for r in (ext[0],ext[8]):
        X=large.sample(r['law'],4096,np.random.default_rng(r['seed']))
        m=estimator.fit(X,2,'shots',rng=r['seed']+26)
        assert abs(large.H(r['law'],m,r['seed']+700)[0]-r['stats']['shots']['H'])<1.e-10
    net=read('network/network.json')
    assert max(net['errors'].values())<1.e-12 and net['rows'][-1]['t99']==[9918,7600,323]
    print('Passed. Checked all main timing summaries, shot totals and sweep links. Refit 56 main models and two 32D models.')
if __name__=='__main__':main()
