"""Choose K on separate development draws. Compare exact and finite predictions."""
from ip_jobs import *
KLIST=[1,2,3,0]
def candidates():
    for a in [.02,.04,.06,.10,.18,.30,.48,.65,.8,1.12,1.42,1.50]:
        for u in [0.,1.,3.]:
            for mode in ['cz','cs','deph']:yield Pulse(mode,a,u)
    for a in [.005,.025,.08,.16,.3,.5]:
        for u in [0.,1.,3.]:
            yield Pulse('cross',a,u,1)
            for t0 in [.01,.1,.35,.5]:yield Pulse('walk',a,u,1,t0)
        yield Pulse('coord',a,0.,1)
def load():
    global dev
    d=defaultdict(list)
    for r in records(True,False):
        g,X,W=ds.data(r);d[g].append((r['n'],g.counts(X)/len(X),W.mean(0)))
    dev={g:tuple(map(np.array,zip(*a))) for g,a in d.items()}
def train(s):
    ks=KLIST if s.mode in ('cz','cs','deph') else [1]
    res=defaultdict(list)
    for g,(ns,P,W) in dev.items():
        for k,T in tables(g,s,ks).items():
            q=exact(P,T)
            for n in ds.SIZES:
                ix=ns==n
                res[k,n].append((P[ix].ravel(),q[ix].ravel(),W[ix].ravel(),int(ix.sum())))
    result=[]
    for k in ks:
        z={}
        for n in ds.SIZES:
            p,q,w,counts=zip(*res[k,n])
            z[str(n)]=opt(*map(np.concatenate,[p,q,w]),sum(counts))
        result.append([asdict(replace(s,K=k)),z])
    return result
def groups(s):
    tag={1:'single',2:'two',3:'three',0:'grow'}[s.K]
    if s.mode in ('cs','cz'):return [tag]+(['multi'] if s.K!=1 else [])
    if s.mode=='deph':return ['deph_'+tag]+(['deph'] if s.K!=1 else [])
    return [s.mode]
def select(grid):
    out={}
    for n in map(str,ds.SIZES):
        c=defaultdict(list)
        for d,vals in grid:
            v,l,full=vals[n]
            for key in groups(Pulse(**d)):
                c[key].append([v,d,l])
                if key in ['multi','deph','cross']:c['full_'+key].append([full,d,1.])
        config=out[n]={k:min(z,key=lambda a:a[0])[1:] for k,z in c.items()}
        d,l=config['multi'];s=Pulse(**d)
        config['matched']=[asdict(replace(s,mode='deph')),l]
        config['cut']=[asdict(cut(s)),l]
        config['strong']=[asdict(Pulse('cz',.8,0,0)),1.]
    return out
def freeze():
    start=time.time();grid=[]
    with ProcessPoolExecutor(7,initializer=load) as pool:
        for i,gs in enumerate(pool.map(train,candidates())):
            grid+=gs
            if i%15==0:print(i,round(time.time()-start,2),flush=True)
    return dict(grid=grid,policy=select(grid))
if __name__=='__main__' and '--train' in sys.argv:
    check_seeds()
    f=Path('ip_calibration.json')
    db=freeze() if '--read' not in sys.argv else json.loads(f.read_text())
    if '--save' in sys.argv:f.write_text(json.dumps(db))
    else:
        ref=json.loads(f.read_text())
        for n,c in db['policy'].items():
            for k,(s,l) in c.items():
                b,m=ref['policy'][n][k];assert s==b and abs(l-m)<1e-7
    for n,c in db['policy'].items():
        for k,(s,l) in c.items():print(n,k,s,round(l,6))
def test_group(args):
    (g,n),rr,c=args;out=[];ps=[];W=[];sources=[]
    for r in rr:
        _,X,w=ds.data(r);p=g.counts(X)/len(X);ps.append(p);W.append(w.mean(0))
        q={'hist':p,'pilot':model.pilot(g,X)[1],'spectral':droplet.spectral(g,X)}
        sources.append(newdraw(g.labels(X).astype(np.int32),65536,r['seed']+701113))
        out.append(dict(r,res={k:float(score(v,W[-1])) for k,v in q.items()},shots={},emulation={}))
    P=np.stack(ps);W=np.stack(W);pred={};cdf={}
    c=dict(c,mid=c['multi'],local=c['multi'])
    sims=['multi','deph','cross','walk','cut','local','matched','single']
    for k,(d,l) in c.items():
        s=Pulse(**d)
        if k=='local':q=local_exact(P,g,s)
        elif k=='mid':q=exact(P,midpoint(g,s))
        else:
            if s not in cdf:
                T=table(g,s);cdf[s]=(exact(P,T),cumulative(T))
            q=cdf[s][0]
        pred[k]=blend(P,q,l)
        assert abs(pred[k].sum(1)-1).max()<1e-9
        for r,v in zip(out,score(pred[k],W)):r['res'][k]=float(v)
        if k in sims:
            for i,(x,y) in enumerate(sources):
                sd=rr[i]['seed']+411849
                z=local(g,s,x,y,sd) if k=='local' else sample(g,s,x,y,sd,cdf[s][1])
                out[i]['shots'][k]=float(score(blend(P[i],np.bincount(z,minlength=g.M)/len(x),l),W[i]))
    for k in ('cut','matched','mid','local','deph'):
        for r,v in zip(out,dist(pred['multi'],pred[k])):r['emulation'][k]=float(v)
    return out
def study():
    cal=json.loads(Path('ip_calibration.json').read_text())['policy']
    cases=defaultdict(list)
    for r in records(False,False):cases[Grid(r['d'],r['b']),r['n']].append(r)
    rows=[]
    with ProcessPoolExecutor(4) as pool:
        for v in pool.map(test_group,((key,rs,cal[str(key[1])]) for key,rs in cases.items())):
            rows+=v;print('completed',len(rows),flush=True)
    return rows
def report(rows):
    for sig in [False,True]:
        w=[r for r in rows if r['case'].startswith('sign')==sig]
        for n in [0,*ds.SIZES]:
            b=[r for r in w if n==0 or r['n']==n]
            for key in b[0]['res']:
                print('signed' if sig else 'ordinary',n,key,len(b),'%.9f'%avg(b,key),interval(b,'multi',key),interval(b,'multi',key,True))
        for field in ['shots','emulation']:
            for k in w[0][field]:print(sig,field,k,'%.9f'%np.mean([r[field][k] for r in w]))
if __name__=='__main__' and '--train' not in sys.argv:
    f=Path('ip_compact.json');rows=json.loads(f.read_text()) if '--read' in sys.argv else study()
    report(rows)
    if '--save' in sys.argv:f.write_text(json.dumps(rows))
    else:
        for r,q in zip(rows,json.loads(f.read_text()),strict=True):
            assert r['seed']==q['seed'] and max(abs(q['res'][k]-v) for k,v in r['res'].items())<1e-8
