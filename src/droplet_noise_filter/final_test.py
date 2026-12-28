"""Held-out multivariate score, shot tests, exact bias / variance decomposition."""
import numpy as np,echo as e,study as sc,truth,live
from roots import Grid,fwht
from pathlib import Path
import json,sys,time
from concurrent.futures import ProcessPoolExecutor
BASE=627910441
RATES=(16,256,1024,4096,16384)
MAIN=['coherent','dephased','gradient','root','pilot','raw']
def dist(p,q):return np.linalg.norm(np.sqrt(p)-np.sqrt(q))/np.sqrt(2.)
def predictions(g,X):
    emp,pilot,grad,blend,s,v=e.inputs(g,X)
    old_sh=e.protect(emp,grad,len(X));sh=e.protected_shifts(g,emp,grad,len(X));hard=e.mix(grad,sh)
    deph=e.mix(grad,sh,.25)
    out=dict(coherent=hard,dephased=deph,gradient=grad,root=e.root_projection(grad,sh),
             pilot=pilot,raw=emp,blend=blend,frozen=live.law(g,s,v,eta=.1875,frozen=True),
             raw_filter=e.mix(emp,e.shifts_of(emp,len(X),.875)),
             raw_guard=e.mix(grad,e.safe_shifts(g,emp,grad,len(X))),original=e.mix(grad,old_sh),guard_off=e.mix(grad,e.shifts_of(emp,len(X),.75)))
    return out,sh
def run_case(g,name,n,seed,W,acc):
    X=truth.data(name,g,n,seed);p,sh=predictions(g,X);D=g.M
    q=p['coherent'];grad=p['gradient'];h=p['dephased'];H=lambda q:truth.assess(q,W)['H']
    res={k:H(v) for k,v in p.items()}
    for k in MAIN:acc[k]+=np.sqrt(p[k])
    # Every shot included. Paired raw and orbit histograms use the same draws.
    rng=np.random.default_rng(seed+5741293)
    ids=e.orbit_ids(D,sh);size=1<<len(sh)
    def pool(y):return np.bincount(ids,weights=y)[ids]/size
    assert np.max(abs(pool(grad)-q))<1e-12
    for rate in RATES:
        L=D*rate;y=rng.multinomial(L,q,size=6)/L
        res['shot'+str(rate)]=float(np.mean([H(v) for v in y]))
        res['pool'+str(rate)]=float(np.mean([H(pool(v)) for v in y]))
    u=fwht(grad);w=fwht(q);keep=np.ones(D,bool)
    parity=np.array([i.bit_count()%2 for i in range(D)])
    for a in sh:keep&=parity[np.arange(D)&a]==0
    strong=e.fourier_guard(g,p['raw'],len(X),preview=grad)[1];diffF=np.fft.fftn((q-grad).reshape((g.B,)*g.d)).ravel()
    diag=dict(fourier=float(np.max(abs(diffF[strong]),initial=0.)),protected=float(np.max(abs(u[keep]-w[keep]))),removed=float(np.max(abs(w[~keep]),initial=0.)),
              motion=float(dist(grad,q)),move_deph=float(dist(h,q)),closure=float(max(abs(e.mix(h,sh)-q))))
    if name=='joint':
        centers=(((np.arange(D)[:,None]>>(np.arange(g.d)*g.bits))&(g.B-1))+.5)/g.B
        z=2*np.pi*(centers[:,-1]-centers[:,:-1].sum(1));co=np.cos(z);si=np.sin(z)
        for k in MAIN:
            c=2*co@p[k];s=2*si@p[k]
            diag[k+'_C']=float(c);diag[k+'_S']=float(s)
            diag[k+'_noise']=float(D*(p[k]@p[k])-1-(c*c+s*s)/2.)
    quad=lambda v:np.sqrt(np.maximum(0,1-W@np.sqrt(v)))
    return dict(seed=seed,case=name,n=n,D=D,res=res,sh=sh,diag=diag,quad=(quad(q)-quad(grad)).tolist())
def job(i):
    name,d,bits=truth.CASES[i];g=Grid(d,bits);W=truth.continuous_weights(name,g);a=W.mean(0)
    out=[];var=[]
    for n in truth.SIZES:
        acc={k:np.zeros(g.M) for k in MAIN}
        rows=[run_case(g,name,n,BASE+i*1000000+n+97*j,W,acc) for j in range(48)]
        out+=rows
        for key,x in acc.items():
            b=x/len(rows)
            noise=.5*(1-b@b);mse=.5*np.sum((b-a)**2);grid=.5*(1-a@a)
            mean2=np.mean([r['res'][key]**2 for r in rows])
            assert abs(mean2-noise-mse-grid)<2.e-12
            var.append(dict(case=name,n=n,method=key,noise=float(noise),bias=float(mse),grid=float(grid),mean2=float(mean2)))
    return out,var
def report(rows,var):
    assert len(set(r['seed'] for r in rows))==len(rows)==576 and not {r['seed'] for r in rows}&{r['seed'] for r in sc.read('holdout.json')}
    print('Independent datasets',len(rows),'mean H, coherent minus reference with paired 95% interval, wins/ties/losses')
    def summary(z,k):
        a=np.array([r['res']['coherent']-r['res'][k] for r in z])
        return sc.interval(z,'coherent',k),np.array([sum(a<-1.e-12),sum(abs(a)<=1.e-12),sum(a>1.e-12)])
    for k in rows[0]['res']:print(k,'%.10f'%np.mean([r['res'][k] for r in rows]),*summary(rows,k))
    for key in MAIN:
        z=[r for r in var if r['method']==key]
        print(key,'H^2, within, bias, grid',*[np.mean([r[k] for r in z]) for k in ('mean2','noise','bias','grid')])
    for key in ('fourier','protected','removed','closure','motion','move_deph'):
        t=[r['diag'][key] for r in rows];print(key,np.mean(t),max(t),sum(v>1e-12 for v in t))
    print('integration SE',np.std(np.mean([r['quad'] for r in rows],0),ddof=1)/np.sqrt(8))
    for name,*_ in truth.CASES:
        z=[r for r in rows if r['case']==name]
        print(name,'mean #shifts and changed',np.mean([len(r['sh']) for r in z]),sum(r['diag']['motion']>1.e-12 for r in z),'vs gradient',*summary(z,'gradient'),'vs deph',*summary(z,'dephased'))
    for n in truth.SIZES:
        z=[r for r in rows if r['case']=='joint' and r['n']==n]
        print('6D joint target',.85*np.sinc(1/4)**6,'n',n)
        for key in MAIN:
            a=np.array([[r['diag'][key+'_'+j] for j in ('C','S','noise')] for r in z])
            print(key,'C S and off-mode energy',a.mean(0),'std C',a[:,0].std(ddof=1))
if __name__=='__main__':
    if '--read' in sys.argv:report(sc.read('final_test.json'),sc.read('final_parts.json'));sys.exit()
    tic=time.perf_counter();rows=[];var=[]
    with ProcessPoolExecutor(max_workers=6) as pool:
        for a,b in pool.map(job,range(6)):
            rows+=a;var+=b;print(a[0]['case'],len(rows),round(time.perf_counter()-tic,2),flush=True)
    report(rows,var)
    for path,x in [('final_test.json',rows),('final_parts.json',var)]:
        if '--save' in sys.argv:Path(path).write_text(json.dumps(x,separators=(',',':')))
        else:
            v=sc.read(path);assert len(v)==len(x)
            for a,b in zip(v,x):
                if 'res' in a:
                    assert a['seed']==b['seed'] and a['sh']==b['sh'] and max(abs(a['res'][k]-b['res'][k]) for k in a['res'])<1.e-9
                else:assert abs(a['mean2']-b['mean2'])<1.e-9
