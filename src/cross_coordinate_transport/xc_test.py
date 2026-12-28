"""Held-out scores on identical pairs for all finite estimators. Descriptive controls are predeclared."""
from xc import *
import xc_data as ds,model,droplet,time,sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from scipy.stats import t
SIZES=(1024,16384,65536)
def params(n,fine=False,small=False):
    deep=['net','deep','shallow','cs','cz','deph','mid','local','vertical','full_net','full_deph','full_cross','full_mid','full_shallow','shallow_deph','shallow_local']
    large=['shallow','shallow_deph','shallow_local','vertical_shallow','full_shallow','full_shallow_deph','full_cross']
    keys=(large if fine else deep)+['cross','coord','walk']
    out={k:config(n,k,small) for k in keys}
    s,l=out['shallow' if fine else 'net']
    for k in ['deph','vertical','local']:
        out['matched_'+k]=(replace(s,k=0.) if k=='vertical' else replace(s,mode=('localz' if s.mode=='cz' else 'locals') if k=='local' else k),l)
    if not fine:
        out['matched_mid']=(replace(s,mode='mid'),l)
        out['strong']=(Spec('cz',.8,1.,0.,0),1.)
        out['strong_deph']=(Spec('deph',.8,1.,0.,0),1.)
        out['strong_cs']=(Spec('cs',.8,1.,0.,0),1.)
    return out
def fits(g,records):
    rows=[];Xids=[];weights=[];ps=[]
    for r in records:
        _,X,W=ds.data(r);f=W.mean(0)
        ids=g.labels(X).astype(np.int32);p=np.bincount(ids,minlength=g.M)/len(ids)
        h=model.pilot(g,X)[1];z=droplet.spectral(g,X)
        ps.append(p);weights.append(W);Xids.append(ids)
        rows.append(dict(r,res={k:float(score(v,f)) for k,v in [('off',p),('pilot',h),('spectral',z)]},sep={},quad={}))
    return rows,np.stack(ps),np.stack(weights),Xids
def mc_keys(fine):
    return ['shallow','shallow_deph','vertical_shallow','shallow_local','walk','cross','coord','matched_deph','matched_local','matched_vertical','full_shallow','full_shallow_deph','full_cross'] if fine else ['net','deph','mid','cross','coord','walk','local','matched_deph','matched_local','vertical','deep','shallow','full_net','full_deph','full_cross']
def group(entry):
    (g,n),rs=entry;fine=rs[0]['fine'];t0=time.time()
    rows,P,W,ids=fits(g,rs);F=W.mean(1)
    cfg=params(n,fine);low=params(n,fine,True)
    tables={}
    if not fine:
        jobs=defaultdict(set)
        for s,l in list(cfg.values())+[low[k] for k in mc_keys(fine)]:
            if s.mode.startswith('local'):continue
            base=replace(s,mode='bank') if s.mode in ('cs','cz','mid','deph') else s
            jobs[base].add(s.mode)
        for base,methods in jobs.items():
            for k,V in bank(g,base,methods).items():tables[replace(base,mode=k)]=V
        pred={'off':P}
        for k,(s,l) in cfg.items():
            Q=local_exact(P,g,s) if s.mode.startswith('local') else exact(P,tables[s])
            pred[k]=blend(P,Q,l)
        for k,Q in pred.items():
            val=score(Q,F);gap=dist(Q,pred['net'])
            delta=score(pred['net'][:,None,:],W)-score(Q[:,None,:],W)
            for row,v,h,e in zip(rows,val,gap,delta):
                row['res'][k]=float(v);row['sep'][k]=float(h)
                if k in ['mid','cross','local','matched_local','vertical','deph']:row['quad'][k]=e.tolist()
    sources=[newdraw(x,SIZES[-1],r['seed']+1234551) for r,x in zip(rows,ids)]
    for small,spec in [(False,cfg),(True,low)]:
        byspec=defaultdict(list)
        for k in mc_keys(fine):
            s,l=spec[k];byspec[s].append((k,l))
        N=1024 if small else SIZES[-1]
        for s,keys in byspec.items():
            cdf=cumulative(tables[s]) if s in tables and (s.mode in ['cz','cs','mid']) else None
            for i,((x,y),r) in enumerate(zip(sources,rows)):
                z=draw(g,s,x[:N],y[:N],r['seed']+98231137,cdf)
                for S in ([1024] if small else SIZES):
                    q=np.bincount(z[:S],minlength=g.M)/S
                    assert len(q)==g.M and abs(q.sum()-1)<1e-12
                    for k,l in keys:
                        mixed=blend(P[i],q,l)
                        label=k+('_budget' if small else '_'+str(S))
                        r['res'][label]=float(score(mixed,F[i]))
                        if k==('shallow' if fine else 'net') and not fine:r['sep'][label]=float(dist(mixed,pred[k][i]))
    return rows
def interval(rows,k,b,I=False):
    vals=defaultdict(list)
    for r in rows:
        a,c=r['res'][k],r['res'][b];vals[r['case'],r['n']].append(4*(a*a-c*c) if I else a-c)
    x=np.array(list(vals.values()));v=x.var(axis=1,ddof=1)/x.shape[1];mu=x.mean()
    if v.sum()<1.e-34:return np.full(3,mu)
    e=t.ppf(.975,v.sum()**2/(np.sum(v*v)/ (x.shape[1]-1)))*np.sqrt(v.sum())/len(x)
    return np.array([mu,mu-e,mu+e])
def avg(rows,key):return float(np.mean([r['res'][key] for r in rows]))
def report(rows):
    fine=rows[0]['fine'];ref='shallow' if fine else 'net'
    for sig in [False,True]:
        w=[r for r in rows if r['case'].startswith('sign')==sig]
        print('signed' if sig else 'ordinary',len(w))
        if not fine:
            for k in w[0]['res']:
                if k[-1].isdigit() or k.endswith('budget'):continue
                a='full_net' if k.startswith('full_') else ref
                print('ideal',k,'%.9f'%avg(w,k),interval(w,a,k),interval(w,a,k,True),np.mean([r['sep'].get(k,np.nan) for r in w]))
            for k in w[0]['quad']:print('quadrature SE',k,np.std(np.mean([r['quad'][k] for r in w],0),ddof=1)/np.sqrt(8))
        for suffix in ['_1024','_budget','_16384','_65536']:
            for k in mc_keys(fine)+['off','pilot','spectral']:
                b=k if k in ('off','pilot','spectral') else k+suffix
                a=('full_'+ref if k.startswith('full_') else ref)+suffix
                print('mc',suffix,k,'%.9f'%avg(w,b),interval(w,a,b))
        for n in ds.SIZES:
            u=[r for r in w if r['n']==n]
            for s in (['_65536'] if fine else ['','_65536']):
                print('n',n,s or 'ideal',*[k+'=%.8f'%avg(u,k if k in ('off','pilot','spectral') else k+s) for k in ['off',ref,'shallow_deph' if fine else 'deph','shallow_local' if fine else 'local','cross','walk','pilot','spectral']])
def run(fine):
    ds.check()
    groups=defaultdict(list)
    for part in ['main','repeat']:
        for r in ds.jobs(part,fine):
            if fine and r['d']*r['b']!=12:continue
            groups[Grid(r['d'],r['b']),r['n']].append(r)
    start=time.time();rows=[]
    with ProcessPoolExecutor(7) as pool:
        for x in pool.map(group,groups.items()):
            rows+=x;print('done',len(rows),'elapsed',round(time.time()-start,1),flush=True)
    return rows
if __name__=='__main__':
    fine='--fine' in sys.argv;stem='xc_fine' if fine else 'xc_main';f=Path(stem+'.json')
    if '--read' in sys.argv:report(json.loads(f.read_text()));sys.exit()
    rows=run(fine);report(rows)
    if '--save' in sys.argv:f.write_text(json.dumps(rows,separators=(',',':')))
    else:
        for a,b in zip(rows,json.loads(f.read_text()),strict=True):
            assert a['seed']==b['seed'] and max(abs(v-b['res'][k]) for k,v in a['res'].items())<1.e-8
