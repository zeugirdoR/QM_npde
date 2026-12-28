"""Fresh datasets. Exact all-pairs evaluation on compact grids, actual paired draws at both resolutions."""
from pairs import *
from dataclasses import replace
import model,droplet,pair_data as ds,sys,time
from scipy.stats import t
from concurrent.futures import ProcessPoolExecutor
from collections import defaultdict
SIZES=[1024,4096,16384,65536]
TEST=['echo','cs','mid','deph','marg','cross','coord','matched_deph','full_echo','full_deph','full_cross']
def params(n):
    row={k:config(n,k) for k in policy(n)}
    s,l=row['echo']
    for k in ['mid','deph']:row['matched_'+k]=(replace(s,mode=k),l)
    s,l=row['one']
    row['matched_marg']=(replace(s,mode='marg'),l)
    row['strong']=(Spec('quantum',.70,0,0,1),1.)
    return row
def initialize(g,records):
    result=[];ps=[];ws=[];xs=[]
    for r in records:
        g,X,W=ds.data(r)
        ids=g.labels(X).astype(np.int32);p=np.bincount(ids,minlength=g.M)/len(X)
        f=W.mean(0);h=model.pilot(g,X)[1];s=droplet.spectral(g,X)
        result.append(dict(r,res={'off':float(score(p,f)),'pilot':float(score(h,f)),'spectral':float(score(s,f))},sep={},quad={}))
        ps.append(p);ws.append(W);xs.append(ids)
    return result,np.stack(ps),np.stack(ws),xs
def run_group(group):
    (g,n),records=group;rows,P,W,ids=initialize(g,records)
    f=W.mean(1);spec=params(n);exact=not records[0]['fine']
    if exact:
        base={};pred={'off':P}
        for k,(s,l) in spec.items():
            if s not in base:base[s]=Law(g,s).exact(P)
            pred[k]=blend(P,base[s],l)
        s,l=spec['echo'];pred['sym']=blend(P,Law(g,s).exact(P,True),l)
        for k,q in pred.items():
            sc=score(q,f);h=dist(q,pred['echo'])
            err=score(pred['echo'][:,None,:],W)-score(q[:,None,:],W)
            for r,loss,val,delta in zip(rows,sc,h,err):
                r['res'][k]=float(loss);r['sep'][k]=float(val)
                if k in ['mid','deph','cross','matched_deph','sym']:r['quad'][k]=delta.tolist()
    # Each pair is independent given the rows. The ordering of the pair matters.
    # Share the pair schedule across methods; every outcome enters the histogram.
    rngs=[np.random.default_rng(r['seed']+10201947) for r in rows]
    pairs=[batch(x,SIZES[-1],rng) for x,rng in zip(ids,rngs)]
    meta=[];raw={}
    for k in TEST:
        s,l=spec[k]
        if s in raw:Z=raw[s]
        else:
            op=Law(g,s);Z=[]
            for (x,y),r in zip(pairs,rows):Z.append(op.sample(x,y,r['seed']+801014909))
            raw[s]=Z;meta.append([g.m,g.bits,n,k,*op.stats()])
            del op
        for i,(r,z) in enumerate(zip(rows,Z)):
            for N in SIZES:
                active=np.bincount(z[:N],minlength=g.M)/N
                q=blend(P[i],active,l)
                r['res'][k+'_'+str(N)]=float(score(q,f[i]))
                if k=='echo':
                    x,y=pairs[i]
                    B=np.bincount(z[:N]^x[:N]^y[:N],minlength=g.M)/N
                    q2=blend(P[i],.5*(active+B),l)
                    r['res']['sym_'+str(N)]=float(score(q2,f[i]))
                    if exact:r['sep']['echo_'+str(N)]=float(dist(q,pred['echo'][i]))
    return rows,meta
def interval(rows,k,b,I=False):
    vals=defaultdict(list)
    for r in rows:
        a,c=r['res'][k],r['res'][b]
        vals[r['case'],r['n']].append(4*(a*a-c*c) if I else a-c)
    x=np.array(list(vals.values()));v=x.var(axis=1,ddof=1)/x.shape[1];mu=x.mean()
    if v.sum()<1.e-34:return np.full(3,mu)
    e=t.ppf(.975,v.sum()**2/(np.sum(v*v)/(x.shape[1]-1)))*np.sqrt(v.sum())/len(x)
    return np.array([mu,mu-e,mu+e])
def avg(rows,key):return float(np.mean([r['res'][key] for r in rows]))
def summarize(rows):
    fine=rows[0]['fine']
    for sig in [False,True]:
        w=[r for r in rows if r['case'].startswith('sign')==sig]
        print('signed' if sig else 'ordinary',len(w))
        if not fine:
            for k in w[0]['res']:
                if k[-1].isdigit():continue
                b='full_echo' if k.startswith('full_') else 'echo'
                print('ideal',k,'%.9f'%avg(w,k),interval(w,b,k),interval(w,b,k,True),np.mean([r['sep'].get(k,np.nan) for r in w]))
            for k in w[0]['quad']:print('quadrature SE',k,np.std(np.mean([r['quad'][k] for r in w],0),ddof=1)/np.sqrt(8))
        for N in SIZES:
            s='_'+str(N);print('pairs',N,'echo, paired delta vs alternatives')
            for k in TEST+['sym','off','pilot','spectral']:
                comp=k if k in ['off','pilot','spectral'] else k+s
                print('mc',N,k,'%.9f'%avg(w,comp),interval(w,('full_echo' if k.startswith('full_') else 'echo')+s,comp))
        for n in ds.SIZES:
            u=[r for r in w if r['n']==n]
            for s in (['_65536'] if fine else ['','_65536']):
                print('n',n,s or 'ideal',*[k+'=%.8f'%avg(u,k if k in ('off','pilot','spectral') else k+s) for k in ['off','echo','cs','mid','deph','cross','coord','marg','sym','pilot','spectral']])
def run(fine):
    ds.check()
    groups=defaultdict(list)
    for part in ['main','repeat']:
        for r in ds.jobs(part,fine):
            if fine and r['d']*r['b']!=12:continue
            groups[Grid(r['d'],r['b']),r['n']].append(r)
    start=time.time();rows=[];meta=[]
    with ProcessPoolExecutor(5) as pool:
        for res,info in pool.map(run_group,groups.items()):
            rows+=res;meta+=info
            print(len(rows),'elapsed',round(time.time()-start,2),flush=True)
    return rows,meta
if __name__=='__main__':
    fine='--fine' in sys.argv;stem='pair_fine' if fine else 'pair_main';f=Path(stem+'.json')
    if '--read' in sys.argv:summarize(json.loads(f.read_text()));sys.exit()
    rows,meta=run(fine);summarize(rows)
    if '--save' in sys.argv:
        f.write_text(json.dumps(rows,separators=(',',':')));Path(stem+'_cache.json').write_text(json.dumps(meta))
    else:
        for a,b in zip(rows,json.loads(f.read_text()),strict=True):
            assert a['seed']==b['seed'] and max(abs(v-b['res'][k]) for k,v in a['res'].items())<1.e-8
