"""End-to-end ideal laws on fresh data, paired statistics and all-outcome finite shots."""
from mh import *
import os,time,sys
import model,droplet,study,mh_data as ds,mh_local
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from scipy.stats import t as student
SHOTS=(1024,16384,262144,1048576)
def raw(r):
    g,X,W=ds.data(r)
    return r,g.counts(X)/len(X),model.pilot(g,X)[1],droplet.spectral(g,X),W
def score(P,W):
    return np.sqrt(np.maximum(0.,1-np.sum(np.sqrt(P.clip(min=0))*W,axis=-1)))
def dist(P,Q):return np.linalg.norm(np.sqrt(P.clip(min=0))-np.sqrt(Q.clip(min=0)),axis=-1)/np.sqrt(2.)
def interval(rows,k,l,I=False):
    groups=defaultdict(list)
    for r in rows:
        a,b=r['res'][k],r['res'][l];z=4*(a*a-b*b) if I else a-b
        groups[(r['case'],r['n'])].append(z)
    x=np.array(list(groups.values()));u=x.var(axis=1,ddof=1)/x.shape[1]
    if u.sum()<1e-34:return np.full(3,x.mean())
    s=np.sqrt(u.sum())/len(u)
    h=s*student.ppf(.975,u.sum()**2/np.sum(u*u/(x.shape[1]-1)))
    return np.array([x.mean(),x.mean()-h,x.mean()+h])
def avg(rows,k):return np.mean([r['res'][k] for r in rows])
def evaluate(g,groups):
    # All observation summaries have been computed without any true weights.
    rp,p,h,s,w=zip(*groups);P=np.stack(p);H=np.stack(h);W=np.stack(w);w0=W.mean(1)
    res={'off':P,'pilot':H,'spectral':np.stack(s)}
    meta=[];tasks=defaultdict(list)
    for n in ds.SIZES:
        ix=np.flatnonzero([r['n']==n for r in rp]);cfg=policy(n)
        a,t,l=cfg['net']
        opts=[(k,k.removeprefix('pilot_').removeprefix('full_'),v) for k,v in cfg.items()]
        for k in ['pinch','pop','free','product','local','second']:
            opts.append(('matched_'+k,k,[a,t,l]))
        for k in ['net','pinch','pop','free','local']:
            opts.append(('strong_'+k,k,[.55,1.1,1.]))
        opts.extend([('deep','deep',[.55,1.1,1.]),('deep_pinch','deep_pinch',[.55,1.1,1.])])
        for name,key,(a,t,l) in opts:
            base=H if name.startswith('pilot_') else P
            if name not in res:res[name]=np.empty_like(P)
            if key in ['net','product','pinch','second','deep','deep_pinch']:
                L=2*g.m if key.startswith('deep') else g.m
                tasks[(a,L)].append((key,name,ix,t,l))
                continue
            if key=='local':q=mh_local.local(base[ix],g.bits,a,t,g.m)
            else:q=flip(base[ix],rates(g,'smooth' if key=='uniform' else key,a,t))
            res[name][ix]=base[ix]+l*(q-base[ix])
    for (a,L),todo in tasks.items():
        V=launch(g,a,L);pieces=defaultdict(list)
        for key,name,ix,t,l in todo:
            pieces[(('pinch',0) if key.endswith('pinch') else ('second',0) if key=='second' else ('net',t))].append((key,name,ix,t,l))
        for (method,t0),chunk in pieces.items():
            if method=='net':K=kernel(g,a,t0,V,L)
            elif method=='pinch':K=midpoint(V)
            else:K,scale=second(g,a,V,L)
            assert np.max(abs(K.sum(0)-1))<2.e-10 and np.max(abs(K.sum(1)-1))<2.e-10 and K.min()>-1e-11
            meta.append([g.m,g.bits,a,L,method,t0,float(K.trace()/g.M),float(np.mean(K.max(axis=0)))])
            for key,name,ix,t,lam in chunk:
                base=(H if name.startswith('pilot_') else P)[ix]
                if key=='product':q=flip(base,marginal_rates(K))
                else:q=base@K.T
                if name=='matched_second':
                    assert t*t*scale<=1.+1e-12
                    lam*=t*t*scale
                res[name][ix]=base+lam*(q-base)
            del K
        del V
    for k,v in res.items():
        assert np.isfinite(v).all() and v.min()>=-1.e-12 and np.max(abs(v.sum(1)-1))<1e-10,k
    losses={k:score(v,w0) for k,v in res.items()}
    distances={k:dist(res['net'],res[k]) for k in ['off','matched_pinch','matched_pop','matched_free','matched_second','second','matched_local','local','matched_product','uniform']}
    for k in ['pinch','free','pop','local']:distances['strong_'+k]=dist(res['strong_net'],res['strong_'+k])
    quad={k:score(res['net'][:,None,:],W)-score(res[k][:,None,:],W) for k in ['off','matched_pinch','pinch','second','local','pilot']}
    rows=[]
    for i,r in enumerate(rp):
        loss={k:float(v[i]) for k,v in losses.items()}
        if r['part']=='main':
            rng=np.random.default_rng(r['seed']+11865701)
            for k in ['net','pinch','pop','off','free','pilot_net']:
                pi=res[k][i].clip(min=0);pi/=pi.sum()
                for n in SHOTS:
                    q=rng.multinomial(n,pi,size=5)/n
                    loss[k+str(n)]=float(score(q,w0[i]).mean())
        rows.append(dict(r,res=loss,sep={k:float(v[i]) for k,v in distances.items()},quad={k:v[i].tolist() for k,v in quad.items()}))
    return rows,meta
def report(rows):
    for part in ['main','repeat']:
        for stress in [False,True]:
            w=[r for r in rows if r['part']==part and r['case'].startswith('sign')==stress]
            print(part,'stress' if stress else 'ordinary',len(w),'mean H, paired delta H and I, mean separation')
            for k in w[0]['res']:
                if k[-1].isnumeric():continue
                ref='net'
                if k.startswith('strong_'):ref='strong_net'
                if k.startswith('full_'):ref='full_net'
                if k.startswith('pilot_'):ref='pilot_net'
                if k.startswith('deep'):ref='deep'
                sep=np.mean([r['sep'][k] for r in w]) if k in w[0]['sep'] else '-'
                print(k,'%.10f'%avg(w,k),interval(w,ref,k),interval(w,ref,k,True),sep)
            for k,h in [('pilot_net','pilot'),('pilot_net','spectral'),('full_net','off'),('strong_net','off'),('deep','off'),('net','pilot_net')]:
                print('effect',k,h,interval(w,k,h))
            for k in w[0]['quad']:print('integral SE',k,np.std(np.mean([r['quad'][k] for r in w],0),ddof=1)/np.sqrt(8))
            if part=='main':
                for n in SHOTS:print('shots',n,*[avg(w,k+str(n)) for k in ['net','pinch','pop','off','free','pilot_net']])
            for n in ds.SIZES:
                u=[r for r in w if r['n']==n]
                print('size',n,'off net second pinch pop local free pilot spectral',*[avg(u,k) for k in ['off','net','second','pinch','pop','local','free','pilot','spectral']])
def run_all(fine):
    ds.check()
    groups=defaultdict(list);t=time.perf_counter()
    with ProcessPoolExecutor(7) as pool:
        for row in pool.map(raw,sum((ds.jobs(part,fine) for part in ('main','repeat')),[]),chunksize=4):
            r=row[0];groups[Grid(r['d'],r['b'])].append(row)
    rows=[];meta=[]
    print('Observation summaries',time.perf_counter()-t,flush=True)
    for g,obs in groups.items():
        a,b=evaluate(g,obs);rows.extend(a);meta.extend(b);print(g,len(rows),'elapsed',round(time.perf_counter()-t,1),flush=True)
    return rows,meta
if __name__=='__main__':
    fine='--fine' in sys.argv;stem='mh_fine' if fine else 'mh_main';p=Path(stem+'.json')
    if '--read' in sys.argv:report(json.loads(p.read_text()));sys.exit()
    rows,meta=run_all(fine);report(rows)
    if '--save' in sys.argv:
        p.write_text(json.dumps(rows,separators=(',',':')));Path(stem+'_kernels.json').write_text(json.dumps(meta))
    else:
        for x,y in zip(rows,json.loads(p.read_text()),strict=True):
            assert x['seed']==y['seed'] and max(abs(v-y['res'][k]) for k,v in x['res'].items())<2e-9
