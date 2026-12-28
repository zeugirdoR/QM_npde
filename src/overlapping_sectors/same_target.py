"""Hold the target fixed across the previous single-sector rule and the new transfer rule."""
from pathlib import Path
import sys,json,numpy as np
from roots import Grid
import sectors as st, model as m, truth,experiment as ex
def compare(g,r,W):
    X=truth.data(r['case'],g,r['n'],r['seed'])
    s,b,_,_=st.pilots(g,X)
    planes,mag=m.planes(g,s,b*b)
    E=m.Engine(g,s)
    score=lambda q:truth.assess(q,W)['H']
    out={k:r['res'][k] for k in ('root','old','device','blend','nz','local')}
    for name,scale in [('single_normalized',1.),('single_residual',mag)]:
        out[name]=score(E.evaluate(m.rotation(planes,.25*scale)))
    f=st.learn(g,s,b).build(s)
    assert abs(score(f.law())-out['device'])<1.e-10
    return dict(seed=r['seed'],n=r['n'],case=r['case'],res=out,mag=mag)
def report(rows):
    for k in rows[0]['res']:
        print(k,'mean H %.10f'%np.mean([r['res'][k] for r in rows]),'circuit minus control',ex.interval(rows,'device',k))
    print('Nonzero-only circuit minus single-sector normalized',ex.interval(rows,'nz','single_normalized'))
    print('Zero-gradient count',sum(r['mag']<1.e-14 for r in rows))
if __name__=='__main__':
    path=Path('same_target.json')
    if '--read' in sys.argv:report(ex.read(path));sys.exit()
    rows=ex.read('fresh.json')[:288];out=[]
    for name,d,v in truth.CASES:
        g=Grid(d,v);W=truth.continuous_weights(name,g)
        for r in rows:
            if r['case']==name:out.append(compare(g,r,W))
    report(out)
    if '--save' in sys.argv:path.write_text(json.dumps(out,separators=(',',':')))
    else:
        for r,s in zip(out,ex.read(path)):
            assert r['seed']==s['seed'] and max(abs(v-s['res'][k]) for k,v in r['res'].items())<1.e-9
