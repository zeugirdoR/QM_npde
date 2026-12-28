"""Follow-up with direct calibration at 4096 cells and 65536 pairs, plus unused test seeds."""
from xc_test import *
from xc_train import opt
from concurrent.futures import ProcessPoolExecutor
S=65536
def candidates():
    for mode in ['cz','cs','deph']:
        for a in [.18,.48,.80,1.12,1.42]:
            for u in [0.,1.]:yield Spec(mode,a,1.,u)
    for a in [.01,.05,.16,.3,.5]:
        for u in [0.,1.,3.]:yield Spec('cross',a,0.,u)
        for t in [.01,.1,.3,.5]:yield Spec('walk',a,t,0.)
def key(s):
    return 'echo' if s.mode in ['cz','cs'] else s.mode
def records(dev):
    # The development draws are the original development observations on the new grid.
    # The extra test draws have never been used in model fitting or prior scoring.
    if dev:return [r for r in ds.jobs('dev',True) if r['d']*r['b']==12]
    return [dict(r,part='follow',seed=r['seed']+8636441032) for r in ds.jobs('repeat',True) if r['d']*r['b']==12 and not r['case'].startswith('sign')]
def generate(record):
    g,X,W=ds.data(record);ids=g.labels(X).astype(np.int32);p=g.counts(X)/len(X)
    x,y=newdraw(ids,S,record['seed']+80949)
    return g,x,y,p,W.mean(0),X
def train(r):
    g,x,y,p,w,X=generate(r)
    counts=[]
    for s in candidates():
        z=draw(g,s,x,y,r['seed']+170271)
        counts.append(np.bincount(z,minlength=g.M).astype(np.int32))
    return r,p,w,np.array(counts)
def calibrate(rows):
    choices={};grid={}
    for n in ds.SIZES:
        selected=[r for r in rows if r[0]['n']==n]
        p=np.concatenate([r[1] for r in selected]);w=np.concatenate([r[2] for r in selected]);m=len(selected)
        best={};allc=[]
        for i,s in enumerate(candidates()):
            q=np.concatenate([r[3][i] for r in selected])/S
            loss,l,full=opt(p,q,w,m)
            allc.append([asdict(s),l,loss,full])
            if key(s) not in best or loss<best[key(s)][0]:best[key(s)]=[loss,s,l]
        zz={k:[asdict(s),l] for k,(_,s,l) in best.items()}
        ss=best['echo'][1];zz['matched']=[asdict(replace(ss,mode='deph')),best['echo'][2]]
        zz['vertical']=[asdict(replace(ss,k=0.)),best['echo'][2]]
        choices[str(n)]=zz;grid[str(n)]=allc
    return choices,grid
def test(args):
    r,config=args
    g,x,y,p,w,X=generate(r)
    outs={'off':p,'pilot':model.pilot(g,X)[1],'spectral':droplet.spectral(g,X)}
    for k,(d,l) in config.items():
        s=Spec(**d)
        z=draw(g,s,x,y,r['seed']+170271)
        outs[k]=blend(p,np.bincount(z,minlength=g.M)/S,l)
    return dict(r,res={k:float(score(q,w)) for k,q in outs.items()})
def show(db):
    w=db['rows']
    for n in ds.SIZES:
        for k,(s,l) in db['policy'][str(n)].items():print(n,k,s,round(l,8))
    for n in [0,*ds.SIZES]:
        rows=[r for r in w if n==0 or r['n']==n]
        for k in rows[0]['res']:print(n,k,len(rows),'%.9f'%avg(rows,k),interval(rows,'echo',k),interval(rows,'echo',k,True))
if __name__=='__main__':
    f=Path('xc_refit.json')
    if '--read' in sys.argv:show(json.loads(f.read_text()));sys.exit()
    used={r['seed'] for t in ['main','repeat','dev'] for r in ds.jobs(t,True)}|set(json.loads(Path('xc_excluded.json').read_text()))
    extra={r['seed'] for r in records(False)}
    assert len(extra)==240 and not (used&extra)
    st=time.time()
    with ProcessPoolExecutor(7) as pool:
        trainrows=[]
        for w in pool.map(train,records(True)):
            trainrows.append(w)
            if len(trainrows)%20==0:print('development',len(trainrows),round(time.time()-st,2),flush=True)
        choices,grid=calibrate(trainrows);print('parameters frozen',round(time.time()-st,2),flush=True)
        rows=list(pool.map(test,((r,choices[str(r['n'])]) for r in records(False))))
    db=dict(policy=choices,grid=grid,rows=rows);show(db)
    if '--save' in sys.argv:f.write_text(json.dumps(db))
    else:
        for x,y in zip(rows,json.loads(f.read_text())['rows'],strict=True):
            assert x['seed']==y['seed'] and max(abs(y['res'][k]-v) for k,v in x['res'].items())<1.e-9
