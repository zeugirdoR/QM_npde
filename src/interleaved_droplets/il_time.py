"""One model fit + 1024 point queries, including state specifications and both split roles."""
import os
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','BLIS_NUM_THREADS'):os.environ[k]='1'
import numpy as np,time,json,platform,sys
from pathlib import Path
import study
import il_data as ds,il_test as test,interleaved as il,il_linear,il_gates,signed as sg,model,tp_time as baseline,hm_time as prior,twopop as tp,memory as hm,recombine as rc,op_direct,dynamic as dy,trials,truth
KEYS=('net','even','pop','off','damp','linear','host','dual','quad','fine_dual','fine_quad')
def run(row,k,g,X,Q,strings):
    if k.startswith('fine_') or k in ('dual','quad'):
        z=ds.grid(row['case'],True) if k.startswith('fine_') else g
        return baseline.run(k.removeprefix('fine_'),z,X,Q,{},None)
    q=[];p=test.cfg()['net']
    for v,records in zip(sg.split(g,X,folds=8),strings):
        if k=='host':
            args=rc.program(v,il.P)
            y=np.bincount(records,minlength=g.M)/len(records)
        else:
            ax=tp.axis(v,.93);b=tp.target(v,0);root=ax.r;U=np.ascontiguousarray(ax.U)
            angles0=il.P[0]*ax.weights(.01)/4
            u=np.empty_like(root);s=np.empty_like(root)
            prior.lib()(len(root),len(U),4,*[a.ctypes.data for a in (root,b,U,angles0,u,s)])
            if k=='damp':y=tp.normalize((u@u)*root*root+s*s+2*(root@u)*np.cos(.55)**3*root*s)
            else:
                state=hm.Data(dy.Frame(root),u,s)
                if k=='linear':y=il_linear.approximate(state,p)[0]
                elif k=='off':y=op_direct.law(state,il.THETA)
                else:
                    C=il.Joint(state)
                    if k=='even':
                        a,b,n=p;y=np.mean([C.out(a*z,b*t,n) for z in [1,-1] for t in [1,-1]],0)
                    else:y=C.out(*p,prob=k=='pop')
        q.append(y)
    q=np.mean(q,0)
    return model.query(g,q,Q),q
def bench(row):
    g,X,W,_=ds.data(row);rng=np.random.default_rng(row['seed']+148830)
    Q=rng.random((1024,g.d));strings=rng.integers(g.M,size=(8,128))
    ms={k:[] for k in KEYS}
    for trial in range(4):
        for k in rng.permutation(KEYS):
            t=time.perf_counter_ns();val,q=run(row,k,g,X,Q,strings)
            dt=(time.perf_counter_ns()-t)*1.e-6
            if trial:ms[k].append(dt)
            else:
                assert np.isfinite(val).all() and len(val)==1024
                if k!='host':
                    w=W if len(q)==g.M else np.load('weights_'+row['case']+'.npy')
                    val=np.sqrt(max(0.,1.-np.sqrt(q)@w.mean(0)))
                    ref=row['res'][k] if not k.startswith('fine_') else row['more'][k]
                    assert abs(val-ref)<1.e-9,(k,val,ref)
    return dict(case=row['case'],seed=row['seed'],n=row['n'],ms=ms)
def report(out):
    print(out['machine']);print('exact centered seed times, ms',out['scale'])
    for stress in [False,True]:
        w=[r for r in out['rows'] if r['case'].startswith('sign')==stress]
        print('HIGHER' if stress else 'ORDINARY',len(w),'strata. milliseconds per fit, median paired ratio to exact CPU')
        net=np.array([np.median(r['ms']['net']) for r in w])
        for k in KEYS:
            x=np.array([np.median(r['ms'][k]) for r in w]);print(k,round(np.median(x),5),round(np.median(x/net),4))
        rows=[r for r in study.read('il_main.json') if r['case'].startswith('sign')==stress]
        c=[il_gates.counts(ds.grid(r['case']).M,4*u['E'],cycles=2)['cx'] for r in rows for u in r['info']]
        print('CX directed',np.median(c),min(c),max(c))
def scale():
    ans=[]
    for row in [ds.jobs('main')[0],ds.jobs('main')[192],ds.jobs('large')[0]]:
        g,_,_,v=ds.data(row);X=hm.history(v[0],il.P);p=test.cfg()['net'];times=[]
        for _ in range(3):
            t=time.perf_counter();kernel=hm.Compiled(g.m,*il.P[1:]).Z;t1=time.perf_counter()
            C=il.Joint(X,Z=kernel);t2=time.perf_counter();C.out(*p);t3=time.perf_counter()
            C.out(.12,.12,g.m//2);t4=time.perf_counter()
            il_linear.approximate(X,p);t5=time.perf_counter()
            times.append(1.e3*np.diff([t,t1,t2,t3,t4,t5]))
        ans.append([g.M,*np.median(times,0)])
    return ans
if __name__=='__main__':
    if '--read' in sys.argv:report(study.read('il_time.json'));sys.exit()
    rows=[];data=study.read('il_main.json')
    for r,x in zip(data,study.read('il_controls.json')):r['more']=x['res']
    for name,d,b in ds.CASES:
        for n in truth.SIZES:
            rows.append(bench(next(v for v in data if v['case']==name and v['n']==n)))
            print('timing',len(rows),flush=True)
    out=dict(machine=[platform.platform(),platform.python_version(),np.__version__],rows=rows,scale=scale())
    report(out)
    if '--save' in sys.argv:Path('il_time.json').write_text(json.dumps(out))
