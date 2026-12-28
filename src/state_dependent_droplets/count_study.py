"""Additional four-cell population benchmark for directly refreshed count controls."""
import sys,json
import numpy as np
from pathlib import Path
import bernstein as bs, bench as e, sectors as st, live as l
from roots import Grid
# Two-dimensional piecewise-uniform densities. The root-weighted loss is exact here.
LAWS=np.array([[.43,.07,.07,.43],[.42,.12,.29,.17],[.10,.55,.20,.15],[.25,.25,.25,.25]])
g=Grid(2,1)
def inputs(case,N,seed):
    rng=np.random.default_rng(seed)
    cell=rng.choice(4,size=N,p=LAWS[case])
    return (((cell[:,None]>>np.arange(2))&1)+rng.random((N,2)))/2
def set_pilots(s,b):
    # Set known input loaders for this independent run. No parameters change during any run.
    bs.s=s;bs.b=b;bs.p=s*s;z=s+bs.e0
    bs.J=np.eye(4)-2*np.outer(z,z)/(z@z)
    bs.R=np.eye(16)[(bs.labels^bs.j)*4+bs.j]@np.kron(np.eye(4),bs.J)
    bs.psi=bs.R@np.kron(s,s);bs.rho0=np.outer(bs.psi,bs.psi)
    bs.branches=[(np.eye(16),.5,1.),(bs.shift(1),.25,-1.),(bs.shift(2),.25,-1.)]
    bs.controls.cache_clear()
def trial(case,N,seed):
    X=inputs(case,N,seed);s,b,_,_=st.pilots(g,X);v=l.norm(b)
    set_pilots(s,v)
    methods=dict(root=s*s,blend=st.norm2(.75*s+.25*b),live=l.law(g,s,v))
    # A reference solver only, not an implementation of the ideal flow.
    methods['exact_score_ode']=bs.cells(bs.reference(.25)).clip(min=0)
    for m in (1,3,15,31):
        rho=bs.rho0
        for _ in range(2):rho=bs.collision(rho,m,.125)
        methods['m'+str(m)]=bs.cells(rho).clip(min=0)
    f=LAWS[case];res={key:bs.H(q,f) for key,q in methods.items()}
    rng=np.random.default_rng(seed+1829)
    for m in (3,31):
        q=methods['m'+str(m)]
        res['sample'+str(m)]=np.mean([bs.H(rng.multinomial(131072,q)/131072,f) for _ in range(6)])
    return dict(case=case,n=N,seed=seed,res=res)
def summary(rows):
    print('4-cell 2D piecewise-uniform laws, 4 laws x 2 sizes x 24 datasets')
    for key in rows[0]['res']:
        print(key,'mean H %.9f'%np.mean([r['res'][key] for r in rows]),'minus blend',e.interval(rows,key,'blend'))
if __name__=='__main__':
    path=Path('count_study.json')
    if '--read' in sys.argv: summary(e.read(path));sys.exit()
    rows=[trial(k,N,3802042+k*10000+N+i) for k in range(4) for N in [128,1024] for i in range(24)]
    summary(rows)
    if '--save' in sys.argv:path.write_text(json.dumps(rows,separators=(',',':')))
    else:
        for a,b in zip(rows,e.read(path)):
            assert a['seed']==b['seed'] and max(abs(v-b['res'][k]) for k,v in a['res'].items())<1.e-9
