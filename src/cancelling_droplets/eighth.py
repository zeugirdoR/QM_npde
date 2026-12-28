"""Orientation averaging with equal shot probabilities. This cancels density orders one through seven."""
from pathlib import Path
import json,sys,time
import numpy as np
from concurrent.futures import ProcessPoolExecutor
import fourth as m, study as sc, truth, rewrite as r, tune4
from experiment import average,comp
def response(f):
    x=f.s;v=np.zeros_like(x);w=np.zeros_like(x)
    for p,q,sign in f.pairs:
        P=lambda y:r.proj(f.g,y,p);Q=lambda y:r.proj(f.g,y,q)
        pq=P(Q(x));qp=Q(P(x));pqp=P(qp);qpq=Q(pq)
        w+=.25*(pq-qp)-.5*(pqp+qpq)+Q(pqp)+sign*(P(Q(v))-Q(P(v)))
        v+=sign*(pq-qp)
    return 16*(v*v+2*x*w)
def even(f,t):
    return .5*(f.law(t)+f.law(t,orient=-1))
T=tune4.T;ETA=np.array([0.,1.e-6,1.e-5,.00005,.0001,.0002,.0004,.0007,.001,.0015,.002,.003,.004,.005,.0075,.01,.015,.02,.03,.05,.1,.2])
def job(task):
    i,k,config=task;name,d,b=truth.CASES[i];g=m.Grid(d,b)
    W=np.load('weights_'+name+'.npy').mean(0)
    phase='development.json' if config is None else 'results4.json'
    rows=[v for v in sc.read(phase) if v['case']==name]
    rows=rows[::6][k::2] if config is None else rows[k::4]
    out=[]
    for row in rows:
        seed=row['seed'];n=row['n'];X=truth.data(name,g,n,seed);f=m.learn(X,b)
        j=response(f);assert abs(j.sum())<1e-9
        score=lambda p:float(np.sqrt(max(0,1-np.sqrt(p)@W)))
        if config is None:
            out.append([score(even(f,t)) for t in T]+[score(m.normalize_positive(f.s**2+eta*j)) for eta in ETA])
        else:
            t,eta=config;y=even(f,t)
            z={key:row['res'][key] for key in ('strict','short','dephased','gradient','cubic','dual','previous','even','dephased16384')}
            z['eighth']=score(y);z['poly8']=score(m.normalize_positive(f.s**2+eta*j))
            z['matched8']=score(m.normalize_positive(f.s**2+(t**8)*j))
            z['norm']=float(np.linalg.norm(j));z['tv']=float(.5*np.sum(abs(y-f.s**2)))
            z['shot']=float(np.mean([score(v/(16384*g.M)) for v in np.random.default_rng(seed+1461).multinomial(16384*g.M,y,size=6)]))
            out.append(dict(seed=seed,n=n,case=name,res=z))
    return out
def choose(table):
    av=table.mean(0)
    t=sorted(zip(av[:len(T)],T));e=sorted(zip(av[len(T):],ETA))
    print(t[:5],e[:5],flush=True)
    return [float(t[0][1]),float(e[0][1])]
def report(rows):
    print('eighth mean',average(rows,'eighth'),'shot',average(rows,'shot'),'norm>1e-10',sum(z['res']['norm']>1e-10 for z in rows))
    for key in ('strict','short','dephased','gradient','cubic','dual','previous','even','poly8','matched8'):
        print(key,average(rows,key),*comp(rows,'eighth',key))
    for key in ('dephased16384','cubic'):print('shot vs',key,*comp(rows,'shot',key))
if __name__=='__main__':
    if '--read' in sys.argv:choose(np.load('eighth_dev.npy'));report(sc.read('eighth.json'));sys.exit()
    with ProcessPoolExecutor(max_workers=10) as pool:
        tabla=np.vstack(list(pool.map(job,[(i,k,None) for i in range(6) for k in (0,1)])))
        config=choose(tabla);rows=[]
        for z in pool.map(job,[(i,k,config) for i in range(6) for k in range(4)]):rows+=z
    rows.sort(key=lambda z:z['seed']);report(rows)
    if '--save' in sys.argv:
        np.save('eighth_dev.npy',tabla)
        Path('choice8.json').write_text(json.dumps(config))
        Path('eighth.json').write_text(json.dumps(rows,separators=(',',':')))
    else:
        np.testing.assert_allclose(tabla,np.load('eighth_dev.npy'),rtol=0,atol=1e-9)
        for a,b in zip(rows,sc.read('eighth.json')):
            assert a['seed']==b['seed'] and max(abs(v-b['res'][k]) for k,v in a['res'].items())<1e-9
