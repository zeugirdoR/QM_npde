"""Independent random pairs. This tests per-pair simulation, not density estimation risk."""
from pair_rank import *
here=Path(__file__).resolve().parent
for d in [here,here.parent,here.parent/'pair']:
    if (d/'truth.py').exists():
        sys.path.insert(0,str(d))
        break
import truth,trials
from roots import Grid

def inputs(seed=80317902,n=32768):
    cases=truth.CASES+[('sign12',12,1),('uniform20',20,1)]
    for i,(name,d,b) in enumerate(cases):
        g=Grid(d,b);rng=np.random.default_rng(seed+i)
        if name=='uniform20':x=rng.integers(g.M,size=2*n)
        elif name=='sign12':x=rng.choice(g.M,2*n,p=trials.signlaw(6))
        else:x=g.labels(truth.data(name,g,2*n,seed+i))
        yield name,g,x.reshape(-1,2).tolist()

def summary(m,pairs):
    v=[]
    for x,xp in pairs:
        r=[k for i,k,*_ in runs(m,x,xp)]
        v.append((max(r,default=0),sum(1<<k for k in r),sum(k*(1<<k) for k in r)))
    u=np.array(v)
    return dict(n=len(pairs),r_hist=np.bincount(u[:,0],minlength=m+1).tolist(),r_percentiles=np.percentile(u[:,0],[50,95,99,100],method='higher').tolist(),
                mean_entries=float(u[:,1].mean()),mean_work=float(u[:,2].mean()),
                exact_bond4=float((u[:,0]<=5).mean()),exact_bond16=float((u[:,0]<=9).mean()))

def fidelity(g,pairs,setting):
    a,u,phi,L=setting
    theta=angles(g.m,g.bits,L,a,u)
    stats=[]
    for x,xp in pairs:
        r=component_metrics(x,xp,theta,caps=(2,16),phi=phi)
        stats.append([r['largest'],r['rank999'],r['entropy'],r['H']['2'],r['H']['16']])
    v=np.array(stats)
    return dict(n=len(pairs),a=a,u=u,phi=phi,L=L,mean=v.mean(axis=0).tolist(),maximum=v.max(axis=0).tolist(),median=np.median(v,axis=0).tolist())

def printrow(r):
    w=r['lengths']
    print(r['name'],w['r_percentiles'],'cost %.3f %.3f coverage %.7f %.7f'%(w['mean_entries'],w['mean_work'],w['exact_bond4'],w['exact_bond16']),flush=True)
    for u in r['tests']:
        print('  L %2d phi %.3f n %d max_rank %.0f mean_H2 %.5g mean_H16 %.5g max_H16 %.5g'%(u['L'],u['phi'],u['n'],u['maximum'][1],u['mean'][3],u['mean'][4],u['maximum'][4]),flush=True)
def study():
    out=[]
    for name,g,pairs in inputs():
        test=[]
        n=32 if g.m==20 else 12
        for phi in [math.pi,math.pi/2]:
            for L in [1,g.m,2*g.m]:
                test.append(fidelity(g,pairs[:n],(.7,0.,phi,L)))
        row=dict(name=name,m=g.m,bits=g.bits,lengths=summary(g.m,pairs),tests=test)
        printrow(row);out.append(row)
    return out
if __name__=='__main__':
    f=Path(__file__).with_suffix('.json')
    if '--read' in sys.argv:
        for row in json.loads(f.read_text()):printrow(row)
        sys.exit()
    out=study()
    if '--save' in sys.argv:f.write_text(json.dumps(out,indent=1))
    else:
        for r,ref in zip(out,json.loads(f.read_text()),strict=True):
            assert r['lengths']==ref['lengths']
            for test,t in zip(r['tests'],ref['tests'],strict=True):
                np.testing.assert_allclose(test['mean'],t['mean'],rtol=1.e-6,atol=1.e-8)
