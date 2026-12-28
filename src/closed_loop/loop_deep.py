"""Depth scales with input dimension. Same datasets, budget and calibration target."""
from loop_study import *
from scipy.linalg import svdvals
def menu(d):
    for a in (.35,.55,pi/4):
        for u in (0.,3.,12.):
            for mode in ('coh','deph'):
                yield Rule(mode,4,a,u,pi/2,d)
def development(r):
    grid,X,ids,p,w=prep(r);rows=data(ids,r)
    mc=np.array([freq(grid,s,rows,r['seed']+1390259) for s in menu(grid.d)])
    return r['n'],p,w,mc
def select(cal):
    out={}
    for n in ds.SIZES:
        a=[x for x in cal if x[0]==n]
        p=np.concatenate([v[1] for v in a]);w=np.concatenate([v[2] for v in a])
        choices=defaultdict(list)
        for j,s in enumerate(menu(1)):
            q=np.concatenate([v[3][j] for v in a])/B
            v,l,f=opt(p,q,w,len(a));choices[s.mode].append([v,s.a,s.u,l])
        out[str(n)]={k:min(v) for k,v in choices.items()}
    return out
def deep_rules(db,n,d):
    _,a,u,l=db[str(n)]['coh'];_,v,w,z=db[str(n)]['deph']
    return dict(deep=(Rule('coh',4,a,u,pi/2,d),l),deph=(Rule('deph',4,v,w,pi/2,d),z),same=(Rule('deph',4,a,u,pi/2,d),l),cut=(Rule('cut',4,a,u,pi/2,d),l))
def check(arg):
    r,db=arg;grid,X,ids,p,w=prep(r);rows=data(ids,r);res={}
    for key,(s,l) in deep_rules(db,r['n'],r['d']).items():
        q=blend(p,freq(grid,s,rows,r['seed']+1390259)/B,l)
        assert marginal_error(grid,p,q)<1.e-10
        res[key]=float(score(q,w))
    return dict(r,res=res)
def report(db):
    print(db['policy']);rows=db['rows']
    assert [r['seed'] for r in rows]==[r['seed'] for r in records(False) if not r['case'].startswith('sign')]
    if Path('loop_test.json').exists():
        main=json.loads(Path('loop_test.json').read_text())
        for a,r in zip(rows,main):
            assert a['seed']==r['seed']
            for k in ['coh4','pilot','balanced_pilot','spectral','balanced_spectral']:a['res'][k]=r['res'][k]
    for key in rows[0]['res']:print(key,avg(rows,key),interval(rows,'deep',key))
    for n in ds.SIZES:
        w=[r for r in rows if r['n']==n];print('n',n,avg(w,'deep'),interval(w,'deep','deph'),interval(w,'deep','cut'))
def rankcheck():
    out=[]
    for g,d in [(4,4),(4,6),(4,8),(6,6),(4,10)]:
        # All pairs active. Two groups of repeated rows, with every switch controlling distinct values.
        h=g//2;X=[[0]*h+[(1<<d)-1]*h]
        for l in [1,2,d]:
            v=run(Grid(d,1),Rule('coh',g,.55,0.,pi/2,l),X,probs=True)
            # For the complex amplitude, independently construct the action as a tensor circuit.
            N=h*d;z=np.arange(1<<N,dtype=np.int64);cost=np.zeros_like(z)
            for r in range(g):
                occ=[]
                for k in range(d):
                    j=k*h+(r if r<h else (r-h-k)%h)
                    occ.append(((z>>j)&1)^int(r>=h))
                for k in range(d):cost+=occ[k-1]*occ[k]
            phase=np.exp((.5j*pi)*cost);vec=np.zeros_like(phase);vec[0]=1
            def rotate(t):
                c=np.cos(t);s=np.sin(t)
                for j in range(N):
                    m=vec.reshape(-1,2,1<<j);x=m[:,0].copy()
                    m[:,0]=c*x-s*m[:,1];m[:,1]=s*x+c*m[:,1]
            rotate(.55)
            for k in range(l):
                vec*=phase;rotate(((-1)**(k+1))*.55*(1 if k==l-1 else 2))
            err=float(np.max(abs(abs(vec)**2-v)));assert err<1.e-10
            e=svdvals(vec.reshape(1<<(N//2),-1))**2
            assert abs(e.sum()-1)<1e-10
            out.append(dict(g=g,d=d,L=l,r999=int(np.searchsorted(e.cumsum(),.999)+1),max_rank=len(e),error=err))
    return out
if __name__=='__main__':
    f=Path('loop_deep.json');start=time.time()
    if '--read' in sys.argv:
        db=json.loads(f.read_text());report(db);print(db['ranks'])
    else:
        with ProcessPoolExecutor(int(os.environ.get('LOOP_WORKERS','6'))) as pool:
            cal=list(pool.map(development,records(True)));policy=select(cal);del cal
            print('frozen',policy,round(time.time()-start,2),flush=True)
            rows=[]
            for i,r in enumerate(pool.map(check,((r,policy) for r in records(False) if not r['case'].startswith('sign')))):
                rows.append(r)
                if (i+1)%40==0:print(i+1,round(time.time()-start,2),flush=True)
        ranks=rankcheck()
        db=dict(policy=policy,rows=rows,ranks=ranks)
        if '--save' in sys.argv:f.write_text(json.dumps(db))
        else:
            ref=json.loads(f.read_text())
            for a,b in zip(rows,ref['rows'],strict=True):assert a['seed']==b['seed'] and max(abs(b['res'][k]-v) for k,v in a['res'].items())<1e-8
            for a,b in zip(ranks,ref['ranks'],strict=True):assert a['r999']==b['r999']
        report(db);print(ranks)
