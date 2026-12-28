"""Two robustness checks, without changing the main coherent choices."""
from alt_wide import *
def train8(r):
    grid,X,ids,p,w=prep(r);rows=data(ids,r,False)
    return r['n'],p,w,np.array([freq(grid,s,rows,r['seed']+1390259) for s in menu()])
def menu():return [replace(s,g=8) for s in rules() if s.mode=='deph' and s.g==4]
def best(cal):
    out={}
    for n in ds.SIZES:
        sel=[v for v in cal if v[0]==n]
        p=np.concatenate([v[1] for v in sel]);w=np.concatenate([v[2] for v in sel]);cand=[]
        for j,s in enumerate(menu()):
            q=np.concatenate([v[3][j] for v in sel])/B
            val,l,v=opt(p,q,w,len(sel));cand.append([val,asdict(s),l])
        out[str(n)]=min(cand,key=lambda x:x[0])
    return out
def repeat(arg):
    r,w8=arg;grid,X,ids,p,w=prep(r);n=r['n'];sd=r['seed']
    s,l=fitted(n,'coh4')
    def loss(s,l,seed,rows):
        return float(score(blend(p,freq(grid,s,rows,seed+1390259)/B,l),w))
    ruleset={k:fitted(n,k) for k in ['coh4','same_cut4','deph4','same_mid4','row4','perm']}
    d={k:[] for k in ruleset}
    for j in range(1,5):
        seed=sd+3071954317*j;rows=group_input(ids,B,seed+155819)
        for k,(rule,wt) in ruleset.items():d[k].append(loss(rule,wt,seed,rows))
    _,spec,lam=w8
    return dict(r,rep=d,res={k:float(np.mean(z)) for k,z in d.items()},deph8=loss(Rule(**spec),lam,sd,data(ids,r,False)))
def output(db):
    w=db['rows'];print('Dephased 8',db['policy'])
    for k in w[0]['res']:print('repeat',k,avg(w,k),interval(w,'coh4',k))
    table={r['seed']:r for r in w};rows=json.loads(Path('alt_wide.json').read_text())
    for r in rows:r['res']['deph8']=table[r['seed']]['deph8']
    print('8 on subset',avg(rows,'deph8'),interval(rows,'transfer8','deph8'))
    for n in ds.SIZES:
        ww=[r for r in rows if r['n']==n]
        print(n,avg(ww,'deph8'),interval(ww,'transfer8','deph8'))
if __name__=='__main__':
    file=Path('alt_confirm.json')
    if '--read' in sys.argv:output(json.loads(file.read_text()))
    else:
        with ProcessPoolExecutor(int(os.environ.get('ALT_WORKERS','11'))) as pool:
            conf=best(list(pool.map(train8,records(True))))
            print('Dephasing settings frozen',conf,flush=True)
            out=list(pool.map(repeat,((r,conf[str(r['n'])]) for r in records(False) if not r['case'].startswith('sign'))))
        db=dict(policy=conf,rows=out)
        if '--save' in sys.argv:file.write_text(json.dumps(db))
        else:
            for r,v in zip(out,json.loads(file.read_text())['rows'],strict=True):
                assert r['seed']==v['seed'] and abs(r['deph8']-v['deph8'])<1e-8 and max(abs(r['res'][k]-v['res'][k]) for k in r['res'])<1e-8
        output(db)
