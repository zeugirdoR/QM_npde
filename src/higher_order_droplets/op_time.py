"""End-to-end warm CPU wall times and literal circuit inventory."""
import os
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','BLIS_NUM_THREADS'):os.environ[k]='1'
import sys,json,time,platform,op_pinch
from pathlib import Path
import numpy as np
import hm_time as prior,hm_graph,hm_gates,op_gates,op,op_direct,op_tune,op_test as test
import signed as sg,twopop as tp,dynamic as dy,memory as hm,recombine as rc,study,model,trials,truth
KEYS=['net','history','off','net_sparse2','damp','dual','quad','host']
def run(k,g,X,Q,strings,count=8):
    if k in ('quad','dual'):return prior.run(k,g,X,Q,{},None)
    theta=test.policy()['net' if count==8 else 'net2']
    parts=[]
    for v,bits in zip(sg.split(g,X,folds=count),strings):
        if k=='host':
            inputs=rc.program(v,op.P);r=np.bincount(bits,minlength=g.M)/len(bits)
        elif k=='damp':r=prior.pred(v,'damp',dict(net=op.P))
        elif k=='off':r=prior.pred(v,'net',dict(net=op.P))
        else:
            ax=tp.axis(v,.93);b=tp.target(v,0);root=ax.r
            U=np.ascontiguousarray(ax.U);angles0=op.P[0]*ax.weights(.01)/4
            u=np.empty_like(root);s=np.empty_like(root)
            prior.lib()(len(root),len(U),4,*[x.ctypes.data for x in (root,b,U,angles0,u,s)])
            data=hm.Data(dy.Frame(root),u,s)
            r=op_pinch.law(data) if k=='pinch_opt' else op_direct.law(data,theta,k.removeprefix('net_'))
        parts.append(r)
    q=np.mean(parts,0);return model.query(g,q,Q),q
def bench(row,count):
    name=row['case'];_,d,b=next(y for y in trials.CASES if y[0]==name)
    g=sg.Grid(d,b);X,W=trials.sample(name,g,row['n'],row['seed'])
    rng=np.random.default_rng(row['seed']+48481);Q=rng.random((1024,g.d))
    strings=rng.integers(g.M,size=(count,1024//count))
    keys=KEYS+(['pinch_opt'] if count==8 else [])
    ms={k:[] for k in keys}
    for j in range(4):
        for k in rng.permutation(keys):
            tic=time.perf_counter_ns();val,q=run(k,g,X,Q,strings,count);dt=(time.perf_counter_ns()-tic)*1.e-6
            if j:ms[k].append(dt)
            else:
                assert np.isfinite(val).all() and len(val)==1024
                if k!='host':
                    h=np.sqrt(max(0.,1.-np.sqrt(q)@W.mean(0)))
                    tag=k if count==8 or k in ('dual','quad') else 'two_'+k
                    assert abs(h-row['res'][tag])<2.e-9,(k,h,row['res'][tag])
    return dict(case=name,n=row['n'],seed=row['seed'],ms=ms,folds=count)
def scaling():
    rng=np.random.default_rng(34278);out=[]
    for m in [4,8,12,16,20]:
        D=1<<m;r,b=np.sqrt(rng.dirichlet(np.ones(D),2))
        v=r*(r@b)+np.cos(1.1)*(b-r*(r@b));s=np.sin(1.1)*(b-r*(r@b))
        X=hm.Data(dy.Frame(r),v,s)
        if m<=12:
            times=[];sparse=[]
            for trial in range(3):
                h=time.perf_counter();C=hm.Compiled(m,*op.P[1:]);times.append(1.e3*(time.perf_counter()-h))
                op.sparse_kernel.cache_clear();h=time.perf_counter();op.sparse_kernel(m,2);sparse.append(1.e3*(time.perf_counter()-h))
        h=time.perf_counter();S=op.Sampler(X,.35);setup=1.e3*(time.perf_counter()-h)
        samp=[]
        for _ in range(7 if m<20 else 3):
            h=time.perf_counter();S.draw(rng);samp.append(1.e3*(time.perf_counter()-h))
        out.append(dict(m=m,setup=setup,sample=np.median(samp),dense_build=np.median(times) if m<=12 else None,sparse_build=np.median(sparse) if m<=12 else None))
    return out
def report(val):
    print(val['machine']);print(val['scaling'])
    sizes={name:1<<(d*b) for name,d,b in trials.CASES}
    for count in [8,2]:
        for stress in [False,True]:
            block=[r for r in val['rows'] if r['case'].startswith('sign')==stress and r['folds']==count]
            print(count,'folds','STRESS' if stress else 'ORDINARY',len(block),'strata, ms, median ratio to coherent')
            for k in block[0]['ms']:
                ms=np.array([np.median(v['ms'][k]) for v in block])
                print(k,round(np.median(ms),5),round(np.median(ms/[np.median(v['ms']['net']) for v in block]),4))
            rows=[r for r in study.read('op_main.json') if r['case'].startswith('sign')==stress]
            gates=[op_gates.counts(sizes[r['case']],4*e)['cx'] for r in rows for e in r['info'][str(count)]['E']]
            print('CX all directed fits',np.median(gates),min(gates),max(gates))
if __name__=='__main__':
    if '--read' in sys.argv:report(study.read('op_time.json'));sys.exit()
    data=study.read('op_main.json');rows=[]
    for count in (8,2):
        for name,d,b in trials.CASES:
            for n in truth.SIZES:
                rows.append(bench(next(v for v in data if v['case']==name and v['n']==n),count))
                print('timing',len(rows),flush=True)
    val=dict(rows=rows,scaling=scaling(),machine=[platform.platform(),platform.python_version(),np.__version__])
    report(val)
    if '--save' in sys.argv:Path('op_time.json').write_text(json.dumps(val))
