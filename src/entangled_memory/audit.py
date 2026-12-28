"""Check packaged results, all example programs and intermediate entanglement."""
import json
from pathlib import Path
import numpy as np
import report,gates,memory,demo,bench,truth
from roots import Grid
from correction import Calibration

def load(k):return json.loads(Path(k+'.json').read_text())
def seeds(z):return [v['seed'] for v in z]
def verify_demo():
    store=load('demo/fit');rows=np.load('demo/rows.npy')
    assert np.array_equal(rows,demo.rows())
    iterlog=iter(enumerate(store['programs']));scores=[]
    def submit(text,S):
        i,r=next(iterlog)
        assert Path(f'demo/split_{i:02}.qasm').read_text()==text and sum(r['hist'])==S
        state=gates.simulate(text)
        pmf=np.bincount([i.bit_count() for i in range(32)],weights=abs(state)**2)
        assert np.max(abs(pmf-r['pmf']))<1e-10
        assert text.count('measure ')==5 and 'reset' not in text
        lines=text.splitlines();header=lines[:9];meas=lines[-5:]
        # Each step has 5 rotations and 3 gates on each of 10 pairs.
        assert len(lines)==14+35*r['updates']
        for step in sorted(set([1,r['updates']//2,r['updates']])):
            if step>0:
                ket=gates.simulate('\n'.join(lines[:9+35*step]+meas))
                scores.append(gates.one_qubit_entropy(ket))
        return r['hist']
    m=memory.fit(rows,1,'submit',submit=submit)
    assert next(iterlog,None) is None and m.resources==store['resources']
    assert min(scores)>1e-8 and m.rules==store['rules']
    assert [t.tolist() for _,t in m.factors]==store['factors']
    assert abs(m.pdf(bench.cells(Grid(3,1))).mean()-1)<1e-12
    print('Serialized demo programs',len(store['programs']),'shots',m.resources['shots'],
          'one-qubit entropy across first, middle and final prefixes',min(scores),max(scores))
def check():
    if not __debug__:raise RuntimeError('Use Python without optimization flags.')
    z=report.read();c=load('confirm');r=load('large')
    assert len(set(seeds(z)+seeds(c)+seeds(r)))==256+128+16
    assert len(c)==128 and len(r)==16
    assert seeds(z[::8])==seeds(load('corrected'))==seeds(load('average'))
    assert seeds(r)==seeds(load('wide_corrected'))
    assert min(a['gap'] for a in load('average'))>0
    for rows,key in [(z,'shots'),(c,'cal_shots')]:
        for x in rows:
            u=x['stats'][key]['resources']
            assert u['K']==x['d']+2 and u['shots']==4096*u['splits'] and u['drift']<1e-7
            for k in ('grid','hist','forest'):
                assert x['stats'][key]['ms']>x['stats'][k]['ms']
            if key=='cal_shots':
                assert all(np.median(t)==x['stats'][k]['ms'] for k,t in x['clocks'].items())
    q=load('strong/strong')['rows']
    assert len(q)==288 and np.median([x['rank99'] for x in q if x['K']==16])==198
    assert np.mean([abs(x['q']-.5) for x in q if x['K']==16])<.00036
    q=load('broken/broken')
    assert len(q)==112 and max(v['tv_bound'] for v in q if v['cap']==8)<8.58e-7
    print('Verified recorded metrics and trial identities for 400 fits and both chain studies.')
    demo.kernels();verify_demo()
    if memory.native:
        cal={}
        for rows,k in [(z,'shots'),(c,'cal_shots')]:
            for key,group in report.groups(rows):
                row=group[0];g=Grid(row['d'],row['bits'])
                X=truth.data(row['law'],g,row['N'],row['seed'])
                if g.d not in cal:cal[g.d]=Calibration(g.d+2)
                m=memory.fit(X,g.bits,'shots',rng=row['seed']+35,calibration=cal[g.d] if k=='cal_shots' else None)
                assert m.rules==row['stats'][k]['rules']
                assert m.resources['shots']==row['stats'][k]['resources']['shots']
                assert abs(m.pdf(bench.cells(g)).mean()-1)<1e-10
        print('Refitted 16 primary/confirmation examples across all eight strata.')
    print('PASS')
if __name__=='__main__':check()
