"""Independent growth check. Freeze angles learned on the six-family benchmark."""
from pathlib import Path
from time import perf_counter_ns
import numpy as np,sys,json
import rewrite as r,study as sc,truth,turns as tr,depth,model,timing,rewrite_gate,cubic
from experiment import H,comp,average,angles
NS=(256,1024,4096)
def source(name,n,seed):
    g,p=depth.design(name);rng=np.random.default_rng(seed)
    z=rng.choice(g.M,n,p=p)
    X=(((z[:,None]>>(2*np.arange(3)))&3)+rng.random((n,3)))/4
    return g,p,X
def config(n,choice):
    L=3*n//256
    return L,np.array(choice['coherent'])*np.sqrt(3)/L,np.array(choice['dephased'])/np.sqrt(L)
def job(args):
    i,name,n=args
    choice=sc.read('choice.json')
    rows=[]
    L,c,d=config(n,choice);base=np.array(choice['coherent'])/np.sqrt(3.)
    for j in range(48):
        seed=61307517+1000000*i+173*j+n
        g,p,X=source(name,n,seed);src=tr.source(g,X);f=r.fit_source(g,src);spec=f.specs(*c,rounds=L)
        q=f.exact(*c,rounds=L)
        y={'action':q,'matched':depth.exact_deph(f,spec),'dephased':depth.exact_deph(f,f.specs(*d,rounds=L)),
           'one':f.exact(*base),'gradient':f.s**2,'dual':tr.Features(g,src).build(1.).shrink(.30,.20),
           'cubic':cubic.approx(f,*base),'shrink':r.shrink(g,f.s,f.specs(*(np.array(choice['shrink'])/L),rounds=L))}
        vals={k:H(p,v) for k,v in y.items()}
        rng=np.random.default_rng(seed+11415)
        for rate in (256,4096,16384):
            for k in ('action','dephased'):
                L0=rate*g.M
                vals[k+str(rate)]=float(np.mean([H(p,counts/L0) for counts in rng.multinomial(L0,y[k],size=6)]))
        rows.append(dict(case=name,n=n,seed=seed,res=vals))
    return rows
def report(rows):
    for n in (*NS,None):
        z=rows if n is None else [u for u in rows if u['n']==n]
        print('n',n,'N',len(z),'means action, deph, matched, cubic, single, dual',*[average(z,k) for k in ('action','dephased','matched','cubic','one','dual')])
        print('action minus dephased, cubic, one, dual',*[sc.interval(z,'action',k) for k in ('dephased','cubic','one','dual')])
    for k in ('dephased','matched','one','gradient','dual','cubic','shrink'):print(k,*comp(rows,'action',k))
    for rate in ('256','4096','16384'):
        print('readout',rate,average(rows,'action'+rate),'vs cubic, same-budget dephased',*[sc.interval(rows,'action'+rate,k) for k in ('cubic','dephased'+rate)])
def timing_run(rows):
    choice=sc.read('choice.json');out=[]
    for rec in rows[::48]:
        name,n,seed=rec['case'],rec['n'],rec['seed']
        g,p,X=source(name,n,seed);L,c,d=config(n,choice);base=np.array(choice['coherent'])/np.sqrt(3.)
        methods=['dual','cubic','one','action','dephased','bound','host','dhost']
        times={k:[] for k in methods}
        rng=np.random.default_rng(seed+81363);Q=rng.random((1024,3))
        f=r.learn(X,2);shots=16384*g.M
        hist=rng.multinomial(shots,f.exact(*c,rounds=L))
        dhist=rng.multinomial(shots,depth.exact_deph(f,f.specs(*d,rounds=L)))
        for rep in range(8):
            for k in rng.permutation(methods):
                start=perf_counter_ns()
                src=tr.source(g,X)
                if k=='dual':q=tr.Features(g,src).build(1.).shrink(.30,.20)
                else:
                    f=r.fit_source(g,src)
                    if k=='action':q=f.exact(*c,rounds=L)
                    elif k=='one':q=f.exact(*base)
                    elif k=='cubic':q=cubic.approx(f,*base)
                    elif k=='dephased':q=depth.exact_deph(f,f.specs(*d,rounds=L))
                    else:
                        dep=k=='dhost';spec=f.specs(*(d if dep else c),rounds=L)
                        if k=='bound':pars=timing.bind(g,f.s,spec)
                        else:ops=rewrite_gate.ops(g,f.s**2,spec,dep)
                        counts=dhist if dep else hist
                        if counts.sum()!=shots or counts.min()<0:raise ValueError
                        q=counts/shots
                answer=model.query(g,q,Q)
                elapsed=(perf_counter_ns()-start)/1e6
                if rep:times[k].append(elapsed)
                if k in ('host','dhost'):del ops
                if k in rec['res']:assert abs(H(p,q)-rec['res'][k])<1e-11
        out.append(dict(case=name,n=n,seed=seed,times=times))
    return out
def time_report(out):
    for n in NS:
        z=[rec for rec in out if rec['n']==n]
        print(n,{key:round(float(np.median([np.median(row['times'][key]) for row in z])),4) for key in z[0]['times']})
if __name__=='__main__':
    if '--time' in sys.argv:
        if '--read' in sys.argv:time_report(sc.read('longtime.json'));sys.exit()
        out=timing_run(sc.read('fresh.json'));time_report(out)
        if '--save' in sys.argv:Path('longtime.json').write_text(json.dumps(out,separators=(',',':')))
    else:sc.run(job,[(i,k,n) for i,k in enumerate(('triple','rough')) for n in NS],'fresh.json',report)
