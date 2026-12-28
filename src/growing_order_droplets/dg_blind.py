"""No classical discovery. Randomly preselect an order-r support independently per shot."""
from dg_test import *
def blind(g,X,t=np.pi/2):
    # Get the exact pooled law of the physical mixture without enumerating its circuits.
    low,_=modes(g);sel=low==order(g.d)
    spec=fwht(g.counts(X))/len(X)
    spec[~sel]=0.
    b=(np.sin(t)**order(g.d)/sel.sum())*spec
    q=(1.+fwht(b))/g.M
    assert q.min()>-1e-13 and abs(q.sum()-1)<1e-12
    return np.maximum(q,0.)
def job_blind(r):
    g,X,p,mask,a=hidden(r['d'],r['n'],r['a'],r['seed'])
    y=blind(g,X);M=np.sum(modes(g)[0]==r['order'])
    raw=score(g,g.labels(X),mask)
    assert abs(y@character(g,mask)-raw/M)<1e-12
    w=np.sqrt(p)
    return dict(seed=r['seed'],case=r['case'],n=r['n'],a=r['a'],d=r['d'],part=r['part'],masks=int(M),res=dict(blind=risk(y,w),uniform=r['res']['uniform'],chain=r['res']['chain']))
def check():
    rng=np.random.default_rng(816301)
    for d in [3,4,5,6,8]:
        g=Grid(d,1);X=rng.random((41,d))
        for t in [.15,.94,np.pi/2]:
            laws=[]
            for k in np.flatnonzero(modes(g)[0]==order(d)):
                z=local(g,g.labels(X),k);a=exchange(z,[t]*order(d))
                laws.append((1.+a*character(g,k))/g.M)
            assert np.max(abs(blind(g,X,t)-np.mean(laws,0)))<2e-14
    print('15 blind mixture checks passed.')
def show(data):
    for a in [.8,.2]:
        for n in [256,4096]:
            for d in [6,9,12,15]:
                u=[r for r in data if r['d']==d and r['a']==a and r['n']==n]
                print(a,n,d,'M',u[0]['masks'],'blind',avg(u,'blind'),'selected',avg(u,'chain'),'uniform',avg(u,'uniform'),'paired',interval(u,'blind','uniform'))
if __name__=='__main__':
    path=Path('dg_blind.json');check()
    if '--read' in sys.argv:show(json.loads(path.read_text()));sys.exit()
    source=[r for r in json.loads(Path('dg_results.json').read_text()) if 'a' in r]
    with ProcessPoolExecutor(6) as pool:data=list(pool.map(job_blind,source,chunksize=6))
    show(data)
    if '--save' in sys.argv:path.write_text(json.dumps(data,separators=(',',':')))
    else:
        for x,y in zip(data,json.loads(path.read_text()),strict=True):
            assert x['seed']==y['seed'] and abs(x['res']['blind']-y['res']['blind'])<1e-10
