"""Exact long-depth stress test on two new three-variable laws, through 96 writes."""
import rewrite as r,study as sc,truth,turns as tr, numpy as np
from experiment import comp,H,average
from roots import Grid
from functools import lru_cache
DEPTH=(1,2,3,6,12,24,48)
def design(name):
    g=Grid(3,2);i,j,k=((np.arange(g.M)>>s)&3 for s in (0,2,4))
    t=np.cos(np.pi/2*(i+j-k)-.6)
    chi=np.array([(-1.)**((x&(3+8+16)).bit_count()) for x in range(g.M)])
    if name=='triple':
        p=(1.+.65*t+.25*chi)/g.M
        assert all(np.max(abs(p.reshape(4,4,4).sum(z)-1/16))<1e-12 for z in range(3))
    else:
        e=np.random.default_rng(48111).normal(size=g.M)
        p=np.exp(.75*np.cos(np.pi/2*(i-j))+.9*np.cos(np.pi/2*(k-j))+.5*e)
        p/=p.sum()
    return g,p
def exact_deph(f,specs):
    D=f.g.M;eye=np.eye(D);rho=np.outer(f.s,f.s);cache={}
    for step in specs:
        key=(step[0],step[2]);p=np.sin(step[4]/2)**2
        if key not in cache:cache[key]=eye-2*r.proj(f.g,eye,step)
        R=cache[key]
        rho=(1-p)*rho+p*(R@rho@R.T)
    q=np.diag(rho).copy();assert min(q)>-1.e-11 and abs(sum(q)-1)<1e-10
    return np.maximum(0.,q)
def job(task):
    num,name,n,st=task;g,p=design(name);choice=sc.read('choice.json');rows=[]
    for j in range(st,st+16):
        seed=34410613+1000000*num+n+137*j
        rng=np.random.default_rng(seed);z=rng.choice(g.M,n,p=p)
        X=(((z[:,None]>>(2*np.arange(3)))&3)+rng.random((n,3)))/4
        src=tr.source(g,X);f=r.fit_source(g,src)
        dual=tr.Features(g,src).build(1.).shrink(.30,.20)
        res={'gradient':H(p,f.s**2),'dual':H(p,dual)}
        for depth in DEPTH:
            c=np.array(choice['coherent'])/np.sqrt(depth);d=np.array(choice['dephased'])/np.sqrt(depth)
            fixed=np.array(choice['coherent'])/np.sqrt(3.)
            z=f.exact(*c,rounds=depth);dep=exact_deph(f,f.specs(*d,rounds=depth))
            if depth==3:assert np.max(abs(dep-f.dephased(*d)))<1e-11
            shrink=r.shrink(g,f.s,f.specs(*(np.array(choice['shrink'])/depth),rounds=depth))
            # Full-lap coherent evolution at fixed action, plus matched dephasing at the original schedule.
            action=fixed*min(1.,3./depth)
            match=exact_deph(f,f.specs(*c,rounds=depth))
            vals=dict(action=H(p,f.exact(*action,rounds=depth)),match=H(p,match),q=H(p,z),d=H(p,dep),s=H(p,shrink),fixed=H(p,f.exact(*fixed,rounds=depth)))
            res.update({k+str(2*depth):v for k,v in vals.items()})
        for k in ['q','d','s','fixed','action','match']:res[k+'grow']=res[k+('6' if n==256 else '24')]
        rows.append(dict(case=name,n=n,seed=seed,res=res))
    return rows
def report(rows):
    for k in ('gradient','dual'):print(k,average(rows,k))
    for s in [str(v*2) for v in DEPTH]+['grow']:
        print(s,'coh,dep,shrink,fixed',*[average(rows,k+s) for k in ('q','d','s','fixed')],
            'coh-v-dep,shrink,6',*[sc.interval(rows,'q'+s,b) for b in ('d'+s,'s'+s,'q6')])
    for s in ['6','12','24','48','96','grow']:
        print(s,'fixed action, matched H',average(rows,'action'+s),average(rows,'match'+s),'action vs retuned schedule, 6, dual',*[sc.interval(rows,'action'+s,b) for b in ('d'+s,'q6','dual')], 'original vs matched',sc.interval(rows,'q'+s,'match'+s))
    for name in ['triple','rough']:
        v=[r for r in rows if r['case']==name]
        print(name,'grow vs dephased, dual, shrink',*[sc.interval(v,'qgrow',b) for b in ('dgrow','dual','sgrow')])
if __name__=='__main__':
    tasks=[(i,name,n,st) for i,name in enumerate(('triple','rough')) for n in (256,1024) for st in (0,16,32)]
    sc.run(job,tasks,'depth.json',report)
