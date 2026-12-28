"""Check the recorded aggregates and an independent selection of rows, angles and budgets."""
import numpy as np,json
from pathlib import Path
import model as m,benchmark as b,pulse,truth,stress
from roots import Grid
def load(k):return json.loads(Path(k+'.json').read_text())
def main():
    first,second,extra=map(load,('first','second','stress'))
    assert (len(first),len(second),len(extra))==(288,288,336)
    assert len(set(r['seed'] for r in first+second+extra))==912
    for x in (first,second,extra[:288],extra[288:]):
        assert all(0<=v<=1 for r in x for v in r['res'].values())
        assert all(sum(1 for r in x if r['case']==s['case'] and r['n']==s['n'])==24 for s in x[::24])
    for i,key in enumerate(['cross','cross','fixed']):
        rows=[first,second,extra[:288]][i]
        print('group',i+1,'mean H, difference and CI',np.mean([r['res'][key] for r in rows]),b.interval(rows,key,'root'))
    assert b.interval(extra[:288],'shot32768','root')[2]<0<b.interval(extra[:288],'shot8192','root')[1]
    assert b.interval(extra[288:],'fixed','root')[1]<0<b.interval(extra[288:],'fixed','root')[2]
    for a,lab in [(first,'runtime'),(extra[:288],'pulse')]:
        for r,t in zip(a[::24],load(lab)):
            assert r['seed']==t['seed'] and r['case']==t['case'] and r['n']==t['n']
    for name,d,bits in truth.CASES:
        g=Grid(d,bits)
        for dataset in (first,second,extra):
            r=next(r for r in dataset if r['case']==name)
            X=truth.data(name,g,r['n'],r['seed']);p,q,h=m.pilot(g,X)
            P,_=m.planes(g,np.sqrt(p),h);s=np.sqrt(q)
            a=m.laws(g,np.sqrt(p),P);j=m.optimum(m.val(a,h))
            assert j==r['j']
            y=m.laws(g,s,P,steps=[.25])[0]
            assert max(abs(pulse.fit(g,X)-y))<1.e-11
            assert abs(y.sum()-1.)<1.e-11 and y.min()>=0.
            if dataset is not extra:assert np.sum(np.abs(m.change(abs(m.fwd(g,s))**2,m.rotation(P,m.STEPS[j])))>1.e-13)==r['rank']
    print('912 disjoint seeds, paired strata, 24 timing inputs and 18 regenerated fits checked.')
if __name__=='__main__':main()
