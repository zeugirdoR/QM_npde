"""Warm wall time, including learning and 1024 evaluations. Paths with devices use an instant histogram."""
import os,time,sys,json,platform
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[key]='1'
from pathlib import Path
import numpy as np,study as sc,truth,model,sectors as st,echo as e,echo_gate as gates
from collections import Counter
from roots import Grid
METHODS=['pilot','gradient','classical','classical_d','root','free','skip','coherent','dephased','retuned','one']
def one(row,g):
    X=truth.data(row['case'],g,row['n'],row['seed'])
    q,sh=e.protected_fit(g,X);D=g.M
    assert sh==row['sh']
    y=e.mix(q,sh);v=e.mix(q,sh,.25)
    rng=np.random.default_rng(row['seed']+721103);Q=rng.random((1024,g.d))
    ideal=dict(pilot=model.pilot(g,X)[1],gradient=q,classical=y,classical_d=v,root=e.root_projection(q,sh))
    L=D*4096;counts=rng.multinomial(L,y);dcounts=rng.multinomial(L,v)
    timeit={k:[] for k in METHODS};inventory={}
    for trial in range(8):
        for method in rng.permutation(METHODS):
            start=time.perf_counter_ns()
            if method=='pilot':p=model.pilot(g,X)[1]
            elif method=='gradient':
                s,b,*_=st.pilots(g,X);p=sc.tangent(g,s,b/np.linalg.norm(b))
            else:
                g0,masks=e.protected_fit(g,X)
                if method=='classical':p=e.mix(g0,masks)
                elif method=='classical_d':p=e.mix(g0,masks,.25)
                elif method=='root':p=e.root_projection(g0,masks)
                elif method=='skip' and not masks:p=g0
                else:
                    if method!='free':
                        if method=='retuned':cmd=gates.ops(g0,masks,[np.pi]*len(masks),'dephased')
                        else:cmd=gates.ops(g0,masks,mode='coherent' if method=='skip' else method)
                    c=dcounts if method=='dephased' else counts
                    if c.shape!=(D,) or c.min()<0 or c.sum()!=L:raise ValueError
                    p=c/L
                    if method=='skip':p=e.mix(p,masks)
            ans=model.query(g,p,Q)
            stop=time.perf_counter_ns()
            assert len(ans)==1024
            if method in ideal:assert max(abs(p-ideal[method]))<1.e-12
            elif method!='free' and not (method=='skip' and not masks):
                inv=dict(Counter(o[0] for o in cmd));del cmd
                assert inv==inventory.setdefault(str(method),inv)
            if trial:timeit[method].append((stop-start)/1.e6)
    print(row['case'],row['n'],len(sh),'gates',sum(inventory['coherent'].values()),'ms',np.round([np.median(timeit[k]) for k in METHODS],3),flush=True)
    return dict(case=row['case'],n=row['n'],seed=row['seed'],sh=sh,D=D,shots=L,inventory=inventory,times=timeit)
def report(rows):
    x=np.array([[np.median(r['times'][k]) for k in METHODS] for r in rows])
    print(METHODS);print('median ms',np.median(x,axis=0))
    print('faster than exact classical',np.sum(x<x[:,2,None],axis=0))
    for name in ('coherent','dephased','retuned','one'):
        ng=np.array([sum(r['inventory'][name].values()) for r in rows])
        wires=np.array([r['D'].bit_length()-1+len(r['sh'])*(2 if name in ('dephased','retuned') else 1) for r in rows])
        print(name,'gates min median max',ng.min(),np.median(ng),ng.max(),'wires',wires.min(),wires.max(),'median total gates',np.median(ng*np.array([r['shots'] for r in rows])))
if __name__=='__main__':
    if '--read' in sys.argv:report(sc.read('timed.json'));sys.exit()
    print(platform.platform(),platform.python_version(),'one warmup, seven randomized trials per estimator')
    rows=[]
    for i,(name,d,bits) in enumerate(truth.CASES):
        for r in sc.read('final_test.json')[96*i:96*i+96:48]:rows.append(one(r,Grid(d,bits)))
    report(rows)
    if '--save' in sys.argv:Path('timed.json').write_text(json.dumps(rows,separators=(',',':')))
    else:
        for a,b in zip(rows,sc.read('timed.json')):assert a['inventory']==b['inventory']
