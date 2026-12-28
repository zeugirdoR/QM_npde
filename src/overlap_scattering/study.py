from pathlib import Path
import numpy as np
import json,time,math
import dynamics as dy,bench,adaptive as a,general,truth,fast_control
from roots import Grid,fwht
D=512;n=16384;d=10
CASES=['none','one','five','eight','sixteen','locked','broken']
def data(case,seed):
    if case in CASES[:5]:return bench.truth([0,1,5,8,16][CASES.index(case)],seed,n)
    rng=np.random.default_rng(seed)
    ids=np.sort(rng.choice(D//2,8,replace=False))*2
    ids=np.stack((ids,ids+1),axis=1).ravel()
    z=.025*np.exp(2j*np.pi*rng.random(16))
    if case=='locked':z[1::2]=1j*z[::2]
    P=a.estimate(bench.features(ids),z)/bench.M
    pick=rng.choice(bench.M,n,p=P)
    x=rng.integers(2,size=(n,d));x[:,1:]=2*x[:,1:]+bench.v[pick]
    x[:,0]=(bench.phi[pick]-x[:,1:].sum(1))%4
    return (x+rng.random(x.shape))/4,P,ids
def evaluate(P,model):
    ids,z=model
    ph=bench.features(ids)
    re=np.array([1,0,-1,0])[ph]@z.real+np.array([0,1,0,-1])[ph]@z.imag
    q=(1+2*re/max(1.,2*abs(z).sum()))/bench.M
    assert abs(q.sum()-1.)<1.e-10 and min(q)>-1.e-12
    return a.H(P,q)
def runone(case,seed,reps=8):
    X,P,true=data(case,seed);tau=math.sqrt(2*np.log(D)/n)
    A,z,S=bench.prep(X);out={}
    for key,(kind,L,rev,pair) in dy.MODES.items():
        x=dy.mix(z) if pair else z
        q,y=dy.calc(x,S,kind,L,rev)
        h0=evaluate(P,dy.decode(pair,*a.direct(y,tau),D))
        mass=float(np.vdot(y,y).real/S)
        dist=float(abs(q-abs(x)**2/S).sum()/2)
        rng=np.random.default_rng(seed+8101000)
        samples=[]
        for j in range(reps):
            ids,b,T,R,k=dy.get(q,y,S,n,tau,rng)
            fit=dy.decode(pair,ids,b,D)
            samples.append([evaluate(P,fit),len(ids),int(np.array_equal(fit[0],true)),k,T,R])
        out[key]=dict(ideal=h0,energy=mass,tv=dist,shots=samples)
    return dict(case=case,seed=seed,S=float(S),results=out)
def allgrid(g,law,n,seed,W,reps=4):
    X=truth.data(law,g,n,seed);p=g.counts(X)/n
    z=general.spectrum(g,p);z[0]=0;S=float(np.vdot(z,z).real)
    valid=general.conjugates(g)[1];tau=math.sqrt(math.log(g.M)/n)
    out={}
    for key in ('base','equal','far','far3','rev'):
        kind,L,rev,pair=dy.MODES[key]
        q,y=dy.calc(z,S,kind,L,rev)
        h0=truth.assess(general.full(g,*a.direct(y,tau,valid)),W)['H']
        rng=np.random.default_rng(seed+921772);H=[]
        for _ in range(reps):
            idx,w,T,R,k=dy.get(q,y,S,n,tau,rng,valid)
            H.append([truth.assess(general.full(g,idx,w),W)['H'],T,R,len(idx)])
        out[key]=dict(ideal=h0,shots=H)
    return dict(law=law,seed=seed,N=n,grid=truth.assess(fast_control.fit(g,X),W)['H'],results=out)
def values(rows,key,metric='sample'):
    r=[a['results'][key] for a in rows]
    if metric=='sample':return np.array([np.mean(x['shots'],0)[0] for x in r])
    return np.array([x[metric] for x in r])
def summary(rows,allgrid=False):
    keys=list(rows[0]['results'])
    field='law' if allgrid else 'case'
    print('mean H, ideal, readout in order:',*keys, 'then classical selection' if allgrid else '')
    for case in list(dict.fromkeys(x[field] for x in rows))+['ALL']:
        r=[x for x in rows if x[field]==case or case=='ALL']
        print(case,len(r))
        for met in ['ideal','sample']:
            print(met,' '.join('%.6f'%values(r,k,met).mean() for k in keys),('%.6f'%np.mean([x['grid'] for x in r])) if allgrid else '')
        if not allgrid:print('average discovery TV',' '.join('%.4f'%values(r,k,'tv').mean() for k in keys))
        if case in ('ALL','locked','broken','five'):
            for key in keys[1:]:
                ref='beam' if key.startswith('beam_') else 'base'
                print(key,'vs',ref,'paired delta',bench.interval(values(r,key)-values(r,ref)))
def run():
    import sys
    grid='--grid' in sys.argv;file=Path('grid.json' if grid else 'signed.json')
    if '--read' in sys.argv:r=json.loads(file.read_text())
    elif grid:
        r=[]
        for l,(law,dim,bits) in enumerate(truth.CASES):
            g=Grid(dim,bits);W=truth.continuous_weights(law,g)
            for N in truth.SIZES:
                r.extend(allgrid(g,law,N,110076123+l*1000000+N+j*83,W) for j in range(20))
    else:r=[runone(c,913479130+10000*i+j) for i,c in enumerate(CASES) for j in range(32)]
    if '--read' not in sys.argv:file.write_text(json.dumps(r,separators=(',',':')))
    summary(r,grid)
if __name__=='__main__':run()
