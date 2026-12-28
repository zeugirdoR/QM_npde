"""Control with one pulse per spectral bit. The large test uses a direct joint state."""
import time,sys,json
from pathlib import Path
import numpy as np
from scipy.fft import fftn,ifftn
import large,scales as sc,routed,truth,study
from roots import Grid
def get(g,s,gain):
    T=large.position(g,s,'wide');routed.reflect(T,s)
    shape=(g.B,)*g.d
    u=np.ones(g.M)/np.sqrt(g.M)
    col=ifftn((T@u).reshape(shape),norm='ortho').ravel()
    R=fftn((np.expm1(1j*sc.theta(g,gain))*col).reshape(shape),norm='ortho').ravel()
    for i in range(0,g.M,96):
        j=slice(i,i+96)
        T[j]+=u[0]*(R[j,None]+R[None,:])
    return large.route(T,s)
def check():
    rng=np.random.default_rng(17733);err=[]
    for g in (Grid(2,2),Grid(3,2),Grid(2,3),Grid(4,2)):
        for i in range(5):
            s=rng.random(g.M);s/=np.linalg.norm(s);gain=np.r_[1.,rng.random(g.bits)]
            A=get(g,s,gain);B=sc.state(g,s,sc.theta(g,gain),'wide')
            err.append(np.max(abs(A-B)))
    print('wide scale checks',len(err),max(err),flush=True);assert max(err)<1.e-11
def summary(rows):
    for k in rows[0]['res']:
        print(k,np.mean([a['res'][k] for a in rows]),study.interval(rows,k,'selector'))
    print('scale minus original wide',study.interval(rows,'scaled','unscaled'))
def run():
    prev=json.load(open('wide_echo.json'));ref=json.load(open('matched.json'));out=[];start=time.time()
    for law,d,b in truth.CASES:
        g=Grid(d,b);W=truth.continuous_weights(law,g)
        for a in prev:
            if law!=a['case']:continue
            n,seed=a['n'],a['seed'];r=ref[len(out)]
            assert (r['case'],r['n'],r['seed'])==(law,n,seed)
            counts=g.counts(truth.data(law,g,n,seed));s=np.sqrt(routed.pilot(counts))
            q=routed.decode(g,get(g,s,sc.gains(g,counts)));h=routed.metrics(g,W,q,seed+7237768)
            y=dict(selector=r['res']['selector'],unscaled=a['res']['reflect'][0],scaled=h[0],scaled16=h[1],scaled128=h[2])
            out.append(dict(seed=seed,case=law,n=n,res=y))
        print(law,len(out),round(time.time()-start,3),flush=True)
    return out
if __name__=='__main__':
    path=Path('wide_scale.json')
    if '--read' in sys.argv:summary(json.loads(path.read_text()));sys.exit()
    large.setup();check()
    if '--test' in sys.argv:sys.exit()
    out=run();summary(out)
    if '--save' in sys.argv:path.write_text(json.dumps(out,separators=(',',':')))
    else:
        old=json.loads(path.read_text());assert len(out)==len(old)
        for x,y in zip(out,old):
            assert x['seed']==y['seed']
            assert max(abs(y['res'][k]-v) for k,v in x['res'].items())<1.e-10
