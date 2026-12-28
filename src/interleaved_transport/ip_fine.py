"""Separate 4096-cell calibration, raw observation pairs and complete 65536-shot fits."""
from ip_jobs import *
import os
S=65536
def subset(dev):
    seen=defaultdict(int)
    for r in records(dev,True):
        key=r['case'],r['n'];seen[key]+=1
        if seen[key]<=(4 if dev else 16):yield r
def candidates():
    for K in [1,2]:
        for mode in ['cz','cs','deph']:
            for a in [.18,.48,.8,1.12,1.42]:
                for u in [0.,1.]:yield Pulse(mode,a,u,K)
    for a in [.01,.05,.16,.3,.5]:
        for u in [0.,1.,3.]:yield Pulse('cross',a,u,1)
        for t0 in [.01,.05,.16,.3,.5]:yield Pulse('walk',a,0.,1,t0)
def group(s):
    if s.mode in ['cz','cs']:return 'multi' if s.K==2 else 'single'
    return 'deph_single' if s.mode=='deph' and s.K==1 else s.mode
def inputs(r):
    g,X,W=ds.data(r);ids=g.labels(X).astype(np.int32);p=np.bincount(ids,minlength=g.M)/len(X)
    x,y=newdraw(ids,S,r['seed']+701113)
    return g,X,p,W.mean(0),x,y
def train(r):
    g,X,p,w,x,y=inputs(r);out=[]
    for s in candidates():
        z=sample(g,s,x,y,r['seed']+411849)
        out.append(np.bincount(z,minlength=g.M).astype(np.int32))
    return r,p,w,np.array(out)
def freeze(rows):
    choices={};grid={}
    for n in ds.SIZES:
        sel=[r for r in rows if r[0]['n']==n];m=len(sel)
        p=np.concatenate([r[1] for r in sel]);w=np.concatenate([r[2] for r in sel])
        best={};allc=[]
        for i,s in enumerate(candidates()):
            q=np.concatenate([r[3][i] for r in sel])/S
            loss,l,full=opt(p,q,w,m)
            allc.append([asdict(s),l,loss,full])
            k=group(s)
            if k not in best or loss<best[k][0]:best[k]=[loss,s,l]
        c={k:[asdict(s),l] for k,(_,s,l) in best.items()}
        _,s,l=best['multi']
        c['matched']=[asdict(replace(s,mode='deph')),l]
        c['cut']=[asdict(cut(s)),l]
        c['local']=[asdict(s),l]
        choices[str(n)]=c;grid[str(n)]=allc
    return dict(policy=choices,grid=grid)
def test(args):
    r,c=args
    g,X,p,w,x,y=inputs(r);seed=r['seed']+411849
    preds={'hist':p,'pilot':model.pilot(g,X)[1],'spectral':droplet.spectral(g,X)}
    small={};pure={}
    for k,(d,l) in c.items():
        s=Pulse(**d);z=(local if k=='local' else sample)(g,s,x,y,seed)
        q=np.bincount(z,minlength=g.M)/S
        preds[k]=blend(p,q,l);pure[k]=float(score(q,w))
        small[k]=float(score(blend(p,np.bincount(z[:4096],minlength=g.M)/4096,l),w))
    assert all(abs(q.sum()-1)<1e-10 and q.min()>=0 for q in preds.values())
    return dict(r,res={k:float(score(q,w)) for k,q in preds.items()},small=small,pure=pure)
def show(db):
    for n,c in db['policy'].items():
        for k,(s,l) in c.items():print(n,k,s,round(l,7))
    for signed in [False,True]:
        w=[r for r in db['rows'] if r['case'].startswith('sign')==signed]
        for n in [0,*ds.SIZES]:
            rows=[r for r in w if not n or r['n']==n]
            for k in rows[0]['res']:print('signed' if signed else 'ordinary',n,k,len(rows),'%.9f'%avg(rows,k),interval(rows,'multi',k),interval(rows,'multi',k,True))
if __name__=='__main__':
    f=Path('ip_fine.json');cal=Path('ip_fine_cal.json')
    if '--read' in sys.argv:show(json.loads(f.read_text()));sys.exit()
    check_seeds();start=time.time()
    with ProcessPoolExecutor(int(os.environ.get('IP_WORKERS','10'))) as pool:
        if '--frozen' in sys.argv:db=json.loads(cal.read_text())
        else:
            rr=[]
            for i,x in enumerate(pool.map(train,subset(True))):
                rr.append(x)
                if (i+1)%5==0:print('development',i+1,round(time.time()-start,2),flush=True)
            db=freeze(rr)
            if '--save' in sys.argv:cal.write_text(json.dumps(db))
            print('frozen',db['policy'],flush=True)
        rows=[]
        for i,r in enumerate(pool.map(test,((r,db['policy'][str(r['n'])]) for r in subset(False)))):
            rows.append(r)
            if (i+1)%24==0:print('test',i+1,round(time.time()-start,2),flush=True)
    db['rows']=rows;show(db)
    if '--save' in sys.argv:f.write_text(json.dumps(db))
    else:
        for r,q in zip(rows,json.loads(f.read_text())['rows'],strict=True):
            assert r['seed']==q['seed'] and max(abs(q['res'][k]-v) for k,v in r['res'].items())<1e-8
