"""Measure raw observation-to-density fits plus 1024 queries. Time the circuits on CPU only."""
import os
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','BLIS_NUM_THREADS'):os.environ[k]='1'
from ho_models import *
from ho_test import config
import sys,time,json,platform,model,hm_time as prior,op_direct,op_gates,il_data as ds,tp_time as base,recombine as rc,dynamic as dy,ho_sparse,truth
KEYS=['echo','off','echo_random','echo_deph','deph_opt','quartic','cubic_opt','sparse','contrast','contrast_neutral','contrast_deph','contrast2','contrast3','dual','quad','host']
def do(k,g,X,Q,strings,p):
    if k in ('dual','quad'):return base.run(k,g,X,Q,{},None)
    q=[];t=p['echo'];vpol=dict(p,tri=p['tri_gap'])
    for v,records in zip(sg.split(g,X,folds=8),strings):
        if k=='host':
            args=rc.program(v,il.P)
            y=np.bincount(records,minlength=g.M)/len(records)
        else:
            ax=tp.axis(v,.93);b=tp.target(v,0);root=ax.r;U=np.ascontiguousarray(ax.U)
            angles0=il.P[0]*ax.weights(.01)/4
            u=np.empty_like(root);s=np.empty_like(root)
            prior.lib()(len(root),len(U),4,*[a.ctypes.data for a in (root,b,U,angles0,u,s)])
            state=hm.Data(dy.Frame(root),u,s)
            if k=='off':y=op_direct.law(state,il.THETA)
            elif k=='sparse':y=ho_sparse.approximate(state,p['cubic_opt'])[0]
            else:
                C=il.Joint(state)
                if k in ('cubic_opt','quartic'):
                    z=p.get(k,t);u=local(C.x)
                    v=C.x+z**3*u
                    if k=='quartic':v+=z**4*quartic(C.x,u)
                    a=read(C,v);y=positive(row(a,a))
                else:
                    method={'echo_random':'random','echo_deph':'deph','contrast':'tri','contrast_neutral':'neutral','contrast_deph':'tri_deph','contrast2':'tri2','contrast3':'tri3'}.get(k,k)
                    y=density(C,method,vpol)
        q.append(y)
    q=np.mean(q,0)
    return model.query(g,q,Q),q
def bench(r):
    g,X,W,folds=ds.data(r);rng=np.random.default_rng(r['seed']+418759)
    Q=rng.random((1024,g.d));strings=rng.integers(g.M,size=(8,128))
    ms={k:[] for k in KEYS}
    p=config()
    counts=[op_gates.counts(g.M,4*len(tp.axis(v,.93).U))['cx']+48*g.m for v in folds]
    for trial in range(4):
        for k in rng.permutation(KEYS):
            start=time.perf_counter_ns();out,q=do(k,g,X,Q,strings,p)
            dt=1.e-6*(time.perf_counter_ns()-start)
            if trial:ms[k].append(dt)
            else:
                assert np.isfinite(out).all() and len(out)==1024
                if k!='host':
                    loss=np.sqrt(max(0.,1.-np.sqrt(q)@W.mean(0)))
                    assert abs(loss-r['res'][k])<1e-9,(k,loss,r['res'][k])
    return dict(case=r['case'],seed=r['seed'],n=r['n'],ms=ms,counts=counts)
def report(out):
    print(out['machine'])
    for stress in [False,True]:
        w=[r for r in out['rows'] if r['case'].startswith('sign')==stress]
        print('higher' if stress else 'ordinary',len(w),'strata, ms median of medians, paired time ratio to exact')
        net=np.array([np.median(r['ms']['echo']) for r in w])
        for k in KEYS:
            x=np.array([np.median(r['ms'][k]) for r in w])
            print(k,round(np.median(x),5),round(np.median(x/net),4))
        c=[v for r in w for v in r['counts']];print('directed CX',np.median(c),min(c),max(c))
if __name__=='__main__':
    if '--read' in sys.argv:report(study.read('ho_time.json'));sys.exit()
    rows=[];data=study.read('ho_main.json')
    for r,x in zip(data,study.read('ho_compact.json')):
        assert r['seed']==x['seed']
        r['res']['sparse']=x['res']['sparse']
    for name,d,b in ds.CASES:
        for n in truth.SIZES:
            rows.append(bench(next(v for v in data if v['case']==name and v['n']==n)))
            print('timing',len(rows),flush=True)
    out=dict(machine=[platform.platform(),platform.python_version(),np.__version__],rows=rows)
    report(out)
    if '--save' in sys.argv:Path('ho_time.json').write_text(json.dumps(out))
