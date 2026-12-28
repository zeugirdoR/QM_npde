"""Offline release check. Run with assertions enabled in the archive directory."""
from pathlib import Path
import json
import numpy as np
import analyze, certificate, interpret, local, paired
from roots import Grid

def load(name):
    return json.loads(Path(name+'.json').read_text())

def seeds(rows):
    return [r['seed'] for r in rows]

def law(row,archive):
    g=Grid(row['d'],row.get('bits',2))
    matrices=archive[str(row['seed'])]
    route=local.route(g.m,g.d)
    assert matrices.shape==(len(route),4,4)
    assert np.max(abs(matrices.transpose(0,2,1)@matrices-np.eye(4)))<1e-9
    assert np.min(np.linalg.det(matrices))>1-1e-9
    q=local.root(local.forward(g,list(zip(route,matrices))))**2
    assert abs(q.sum()-1)<1e-9 and np.isfinite(q).all()
    return q

def audit():
    if not __debug__:raise RuntimeError('Run Python without optimization flags.')
    rows=analyze.read()
    primary=[r for r in rows if r['cohort']=='main']
    assert len(primary)==256 and len(rows)==320
    events=load('replay')
    assert seeds(events)==seeds(rows)
    assert max(x['caps']['None']['maxerr'] for x in events)<1e-10
    assert max(x['caps']['32']['distance'] for x in events if x['cohort']=='main')<.026
    for kind in ['host','longer']:
        assert seeds(load(kind))==seeds(primary[::8])
    assert all(x['shots']==8*65536 for x in load('host'))
    assert sum(analyze.vec(primary,'deep')<analyze.vec(primary,'compact'))==7
    for k in ['shots','deep']:
        assert np.all(analyze.vec(primary,k,'ms')>=analyze.vec(primary,'compact','ms'))
    counts=np.asarray(load('counts'))
    assert counts.shape==(8,256) and counts.dtype.kind=='i' and np.min(counts)>=0
    assert np.all(counts.sum(axis=1)==65536)
    p,_=interpret.simulate(Path('ridge_9q.qasm').read_text().splitlines())
    assert p.size==256
    examples={483004096:'mixture_13q.qasm',484004096:'joint_13q.qasm'}
    with np.load('gates.npz') as a:
        assert set(a.files)==set(map(str,seeds(rows)))
        for row in rows:
            q=law(row,a)
            if row['seed'] in examples:
                text=Path(examples[row['seed']]).read_text().splitlines()
                assert max(abs(interpret.simulate(text)[0]-q))<1e-10
    pairs=load('paired')
    cert=load('certificates')
    assert len(set(seeds(pairs)))==16 and seeds(pairs)==seeds(cert)==seeds(load('reorder'))
    with np.load('pair_gates.npz') as a:
        assert set(a.files)==set(map(str,seeds(pairs)))
        for r,case in zip(cert,pairs):
            q=law(r,a)
            assert abs(paired.H(q,paired.exact(Grid(r['d'],2)))-case['scores']['deep']['H'])<1e-9
            for eps in certificate.EPS:
                assert certificate.certify(q,eps)['lower']==r['lower'][str(eps)]['lower']
    analyze.report(primary)
    certificate.report(cert)
    print('PASS: 320 fitted programs, 16 structured fits, 48 bond certificates, three QASM programs and eight count totals.')
if __name__=='__main__':audit()
