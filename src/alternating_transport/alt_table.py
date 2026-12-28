"""Amortize the exact cut-channel transition matrix within each fit."""
from alt_time import *
@lru_cache(None)
def tablib():
    f=ct.CDLL(str(Path(__file__).with_name('tabulate.so').resolve()))
    i,x,p,h=ct.c_int,ct.c_double,ct.c_void_p,ct.c_uint64
    f.tab.argtypes=[i,i,i,x,x,x,i,i,p,p,h];f.tab.restype=None
    return f
def tabulate(grid,s,X,seed):
    if not (2<=s.g<=4 and 1<=grid.bits and grid.d>=2 and grid.m<=20 and s.mode in ('cut','cut_half')):raise ValueError('Invalid rule or grid')
    X=np.ascontiguousarray(X,np.int32)
    if not (X.ndim==2 and len(X)>0 and X.shape[1]==s.g and 0<=X.min()<=X.max()<grid.M):raise ValueError('Invalid data')
    out=np.empty_like(X)
    tablib().tab(grid.m,grid.bits,s.g,s.a,s.u,s.c,modes.index(s.mode),len(X),ptr(X),ptr(out),seed)
    return out
def fast_fit(grid,X,s,l,budget,seed):
    ids=grid.labels(X).astype(np.int32);p=np.bincount(ids,minlength=grid.M)/len(ids)
    bg=group_input(ids,budget,seed+155819).reshape(-1,s.g)
    y=tabulate(grid,s,bg,seed+1390259)
    return blend(p,np.bincount(y.ravel(),minlength=grid.M)/budget,l)
def check(r):
    g,X,ids,p,w=prep(r);v=data(ids,r,False).reshape(-1,4);s,_=fitted(len(X),'same_cut4');sd=r['seed']+1390259
    y=tabulate(g,s,v,sd);z=run(g,s,v,sd)
    assert np.array_equal(y,z)
    return int(y.size)
def short():
    rng=np.random.default_rng(35371853)
    for g in (2,3,4):
        for d,b in [(2,1),(2,2),(3,4),(6,2)]:
            for mode in ('cut','cut_half'):
                s=Rule(mode,g,.91,.6,.39);grid=Grid(d,b);v=rng.integers(grid.M,size=(2100,g),dtype=np.int32)
                assert np.array_equal(tabulate(grid,s,v,452),run(grid,s,v,452))
def main():
    timing=json.loads(Path('alt_time.json').read_text())['rows']
    rows={r['seed']:r for r in json.loads(Path('alt_study.json').read_text())['rows']}
    data=[]
    for row in timing:
        seed=row['seed'];r=rows[seed];grid,X,W=ds.data(r)
        points=np.random.default_rng(seed+567175).random((1024,grid.d))
        s,l=fitted(len(X),'same_cut4');vals={}
        for k in np.random.default_rng(seed).permutation(['table','coh4','deph4','pilot','spectral']):
            if k!='table':rule,wt=(None,0.) if k in ['pilot','spectral'] else fitted(len(X),k)
            ts=[]
            for j in range(4):
                st=time.perf_counter_ns()
                if k=='table':q=fast_fit(grid,X,s,l,B,seed);v=model.query(grid,q,points)
                else:q,v=once(grid,X,points,k,rule,wt,seed,False)
                ms=(time.perf_counter_ns()-st)*1.e-6
                if j:ts.append(ms)
                else:assert abs(score(q,W.mean(0))-r['res']['same_cut4' if k=='table' else k])<1.e-9
            vals[k]=ts
        data.append(dict(seed=seed,n=r['n'],times=vals))
    return data
if __name__=='__main__':
    f=Path('alt_table.json')
    if '--read' in sys.argv:db=json.loads(f.read_text())
    elif '--check' in sys.argv:short();print('24 transition checks passed');sys.exit()
    elif '--all' in sys.argv:
        with ProcessPoolExecutor(5) as pool:
            n=sum(pool.map(check,records(False)))
            assert n==B*288
            print(n,'identical labels')
        sys.exit()
    else:db=main()
    if '--save' in sys.argv:f.write_text(json.dumps(db))
    for k in db[0]['times']:print(k,median(db,k))
