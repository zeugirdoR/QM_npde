"""Offline validation of the bundled observations, programs, and statistical summaries."""
from pathlib import Path
from tempfile import TemporaryDirectory
import json,numpy as np
import bench,droplet,lookup,report,counter,circuit,verify
from roots import Grid

def read(key):return json.loads(Path(key+'.json').read_text())
def seeds(rows):return [r['seed'] for r in rows]

def run():
    if not __debug__:raise RuntimeError('Run without Python optimization flags.')
    z=report.read();first=read('first/results');large=read('large')
    assert len(set(seeds(first)+seeds(z)))==512
    assert len(large)==len(set(seeds(large)))==16
    for rows in [z,first]:
        assert all(len(r)==32 for name,r in report.groups(rows))
        assert max(r['err'] for r in rows)<1e-10 and max(r['shot_err'] for r in rows)==0
        for r in rows:
            B=1<<r['bits']
            for k in ('hist','collision','shots'):
                s=r['stats'][k];assert s['size']<=B+(r['d']-1)*B*B
            assert abs(r['stats']['hist']['H']-r['stats']['collision']['H'])<1e-10
    for r in large:
        assert abs(r['stats']['collision']['H']-r['stats']['hist']['H'])<1e-10
        assert all(s['size']<=4+31*16 for s in r['stats'].values())
    assert seeds(read('readout'))==seeds(z[::8]) and seeds(read('cost'))==seeds(z)
    for row,main in zip(read('readout'),z[::8]):
        assert abs(row['steps']['4096']['H']-main['stats']['shots']['H'])<1e-10
    for row,main in zip(read('cost'),z):
        assert row['shots']==main['stats']['collision']['resources']['splits']
    print('512 small fits, 16 large fits, 32 budget checks and 256 counter workloads agree.')
    verify.checks();counter.check()
    with TemporaryDirectory() as tmp:
        path=Path(tmp)
        verify.demo(path)
        for f in path.iterdir():
            assert f.read_bytes()==(Path('demo')/f.name).read_bytes(), f
    X=np.load('demo/rows.npy')
    for k in ('submit','digital'):
        stored=read('demo/'+k)
        it=iter(enumerate(stored['raw']))
        def callback(text,n):
            i,y=next(it); assert sum(y)==n
            assert text==Path('demo/%s_%03d.qasm'%(k,i)).read_text()
            return y
        result=droplet.fit(X,1,k,submit=callback)
        assert next(it,None) is None and result.rules==stored['rules']
        assert result.resources==stored['resources']
        if k=='submit':
            text=Path('demo/query.qasm').read_text()
            assert lookup.decode(lookup.interpret(text),4,4096)[0]==result.pdf(np.ones((1,4))*.75)[0]
    print('PASS. All 60 demo training programs, their counts and the binary density query replayed.')
if __name__=='__main__':run()
