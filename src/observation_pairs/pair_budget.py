"""Follow-up sensitivity check at 1,024 shots. Recalibrate on development data for each readout."""
from pair_test import *
import pair_train as train
from concurrent.futures import ProcessPoolExecutor
S=1024
REPS=4
def evaluate(s):
    # Unconditional active-shot counts have a multinomial law. Reuse seeds across settings.
    rng=np.random.default_rng(74611092)
    d=train.data;outputs={}
    for g,(ns,p,w) in d.items():
        q=Law(g,s).exact(p).clip(min=0);q/=q.sum(1)[:,None]
        outputs[g]=np.stack([rng.multinomial(S,row,size=REPS) for row in q])/S
    vals={}
    for n in ds.SIZES:
        pp=[];qq=[];ww=[];nd=0
        for g,(ns,p,w) in d.items():
            ix=ns==n;nd+=ix.sum()*REPS
            pp.append(np.repeat(p[ix],REPS,axis=0).ravel());ww.append(np.repeat(w[ix],REPS,axis=0).ravel());qq.append(outputs[g][ix].ravel())
        vals[str(n)]=train.opt(*map(np.concatenate,[pp,qq,ww]),nd)
    return [s.params(),vals]
KEYS=['echo','cs','deph','mid','cross','coord','marg']
def followup(policy):
    out=[]
    for fine in [False,True]:
        groups=defaultdict(list)
        for part in ['main','repeat']:
            for r in ds.jobs(part,fine):
                if r['case'].startswith('sign') or (fine and r['b']*r['d']!=12):continue
                groups[(Grid(r['d'],r['b']),r['n'])].append(r)
        for (g,n),rs in groups.items():
            data=[]
            for r in rs:
                _,X,W=ds.data(r);ids=g.labels(X).astype(np.int32);p=np.bincount(ids,minlength=g.M)/n
                x,y=batch(ids,S,np.random.default_rng(r['seed']+994517812))
                data.append((r,x,y,p,W.mean(0)));out.append(dict(r,res={}))
            for k in KEYS:
                for revised in [True,False]:
                    if revised:d,l=policy[str(n)][k];s=Spec(**d)
                    else:s,l=config(n,k)
                    op=Law(g,s)
                    for row,(r,x,y,p,w) in zip(out[-len(rs):],data,strict=True):
                        z=op.sample(x,y,r['seed']+7714211)
                        q=np.bincount(z,minlength=g.M)/S
                        y2=np.bincount(x^y^z,minlength=g.M)/S
                        label=('budget_' if revised else 'old_')+k
                        row['res'][label]=float(score(blend(p,q,l),w))
                        row['res'][label+'_sym']=float(score(blend(p,.5*(q+y2),l),w))
    return out
def show(rows):
    for fine in [False,True]:
        w=[r for r in rows if r['fine']==fine]
        print('subset',fine,len(w))
        for prefix in ['old_','budget_']:
            for suffix in ['','_sym']:
                for k in KEYS:
                    b=prefix+'echo'+suffix;j=prefix+k+suffix
                    print(j,'%.9f'%avg(w,j),interval(w,b,j))
if __name__=='__main__':
    f=Path('pair_budget.json');p=Path('pair_budget_policy.json');c=Path('pair_budget_grid.json')
    if '--read' in sys.argv:show(json.loads(f.read_text()));sys.exit()
    with ProcessPoolExecutor(7,initializer=train.setup) as pool:
        db=list(pool.map(evaluate,train.candidates(),chunksize=5))
    policy=train.select(db);rows=followup(policy);show(rows)
    if '--save' in sys.argv:
        f.write_text(json.dumps(rows,separators=(',',':')));p.write_text(json.dumps(policy,indent=1));c.write_text(json.dumps(db))
    else:
        for a,b in zip(rows,json.loads(f.read_text()),strict=True):
            assert a['seed']==b['seed'] and max(abs(b['res'][k]-v) for k,v in a['res'].items())<1e-8
