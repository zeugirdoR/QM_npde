"""Independent paired benchmarks of excitation-driven correlation growth."""
import sys,json
from pathlib import Path
from functools import lru_cache
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import dynamic as dy,twopop as tp,study,signed as sg,s_test,tp_test,trials,truth,turns
from experiment import H,average,comp
BASE=7278934156
SHOTS=(1024,16384,262144,1048576,16777216)
@lru_cache(None)
def policy():return study.read('dy_policy.json')
def project(F,ax,w,a,xi):
    # Orthonormal basis of the old A tangent space, using an SVD tolerance.
    E=len(ax.U);D=len(w);p=xi*xi;z=w@w
    if not E or z<1e-26:return 0.,0.,0.
    G=ax.gram;lam,O=np.linalg.eigh(G);on=lam>1e-12*lam[-1]
    R=F.apply((O[:,on].T@ax.U)/np.sqrt(lam[on])[:,None])
    projections=turns.walsh(R*w)*np.sqrt(D)
    captured=p@np.einsum('ij,ij->j',projections,projections)
    new=max(0.,z-captured)
    cross=w*turns.walsh(a*xi)*np.sqrt(D);old=R@cross
    return new,new/z,float(np.linalg.norm(cross-old@R))
def unit(v,truthw,rng,shots=True):
    cfg=policy();ax=tp.axis(v,.93);b=tp.target(v,0);r=ax.r;F=dy.Frame(r)
    times=sorted({1.0,*[p[0] for p in cfg.values()]});V,S=dy.seed(ax,b,times)
    def state(p):return V[times.index(p[0])],S[times.index(p[0])]
    def run(p):
        u,s=state(p);_,beta,delta,d=p
        xi=dy.paths(F.m,beta,delta,dy.layer_count(F.m,d))
        return {k:q[0] for k,q in dy.laws(F,u,s,xi,True).items()}
    p=cfg['net'];t,beta,delta,d=p
    u,s=state(p);a,w=dy.fields(F,u,s);L=dy.layer_count(F.m,d)
    xi=dy.paths(F.m,beta,delta,L)[0]
    out=run(p)
    q={('matched_'+k if k in ('deph','residual','simple','flat','damp','no_growth') else k):v for k,v in out.items()}
    for k in ('deph','residual','simple','flat','damp','no_growth','independent'):
        q[k]=run(cfg[k])[k if k in ('deph','residual','simple','flat','damp') else 'net']
    q['before']=run([1.,0.,0.,0])['net']
    q['zero']=r*r
    q['root']=tp.classical(ax,b,.01,.5)
    q['no_history']=run([t,beta,0.,d])['net']
    q['shallow']=run([t,beta,delta,3])['net']
    q['balanced']=run([t,np.pi/4,0.,0])['net']
    q['tangent']=tp.classical(ax,b,.01,t*(r@b)*xi[0])
    if shots:
        for n in SHOTS:
            for k in ('net','matched_deph','matched_residual'):
                q[k+str(n)]=rng.multinomial(n//2,q[k],size=8)/(n//2)
    mass=s@s;h=r@b
    bound=np.sqrt(mass*max(0.,u@u-h*h)*max(0.,1.-xi[0]**2))
    tv=lambda k:.5*abs(q['net']-q[k]).sum()
    assert tv('matched_residual')<=bound+1.e-11
    assert tv('matched_damp')<=bound+(1.-xi[0]**2)*mass+1.e-11
    new,fraction,new_cross=project(F,ax,w,a,xi) if shots else (0.,0.,0.)
    # Sign test of the entire family, scaling t and birth angle by epsilon.
    # delta may stay fixed since no excitation is born at beta=0.
    score=4*h*np.sum(ax.weights(.01)*(ax.U@b)**2)
    g=lambda ref,k:float(4*(np.sqrt(q['net'])-np.sqrt(q[k]))@ref)
    info=dict(E=len(ax.U),mass=mass,leak=new,fraction=fraction,cross=new_cross,
              tv_resid=tv('matched_residual'),tv_damp=tv('matched_damp'),tv_old=tv('matched_no_growth'),tv_history=tv('no_history'),bound=bound,
              target=g(b,'zero'),pop=g(truthw,'zero'),resid_target=g(b,'matched_residual'),resid_pop=g(truthw,'matched_residual'),
              score=score,F0=xi[0])
    return q,info
def job(row):
    g,X,W,folds=sg.data(row);w=W.mean(0);rng=np.random.default_rng(row['seed']+300801)
    parts,info=zip(*(unit(v,w,rng) for v in folds))
    q={k:(parts[0][k]+parts[1][k])*.5 for k in parts[0]}
    q.update(s_test.controls(g,X))
    loss=lambda v:np.sqrt(np.maximum(0.,1.-np.sqrt(v)@w))
    res={k:float(np.mean(loss(tp.normalize(v)))) for k,v in q.items()}
    raw=lambda p:np.sqrt(np.maximum(0.,1.-W@np.sqrt(p)))
    num={k:(raw(q['net'])-raw(q[k])).tolist() for k in ('matched_deph','matched_residual','no_history','matched_damp','damp','no_growth','dual')}
    return dict(row,res=res,info=info,integration=num)
def report(rows):
    seeds={r['seed'] for r in rows}
    assert len(seeds)==len(rows)==768 and not seeds&set(study.read('dy_excluded.json'))
    for stress in (False,True):
        w=[r for r in rows if r['case'].startswith('sign')==stress]
        print('STRESS' if stress else 'ORDINARY',len(w),'mean H, net minus other, 95%, W/T/L')
        for k in w[0]['res']:
            if k[-1].isdigit():continue
            print(k,'%.11f'%average(w,k),*comp(w,'net',k))
        for n in SHOTS:
            a,b,c=[k+str(n) for k in ('net','matched_deph','matched_residual')]
            print('shots',n,average(w,a),average(w,b),average(w,c),study.interval(w,a,b),study.interval(w,a,c))
        for k in w[0]['info'][0]:
            v=np.array([u[k] for r in w for u in r['info']]);print('split',k,np.mean(v),np.median(v),max(v),sum(v>1.e-12),sum(v< -1.e-12))
        for k in w[0]['integration']:print('quadrature SE',k,np.std(np.mean([r['integration'][k] for r in w],0),ddof=1)/np.sqrt(8))
        for name in sorted({r['case'] for r in w}):
            v=[r for r in w if r['case']==name]
            print(name,'net matched_deph matched_residual matched_damp no_history dual',*[round(average(v,k),10) for k in ('net','matched_deph','matched_residual','matched_damp','no_history','dual')])
        for n in truth.SIZES:
            v=[r for r in w if r['n']==n]
            print(n,'vs deph, residual, matched damp, history, dual',*[study.interval(v,'net',k) for k in ('matched_deph','matched_residual','matched_damp','no_history','dual')])
if __name__=='__main__':
    if '--read' in sys.argv:report(study.read('dy_results.json'));sys.exit()
    jobs=[dict(case=trials.CASES[i][0],seed=BASE+i*1000000+n+277*j,n=n) for i in range(9) for n in truth.SIZES for j in range(48 if i<6 else 32)]
    with ProcessPoolExecutor(6) as pool:rows=list(pool.map(job,jobs,chunksize=2))
    report(rows)
    if '--save' in sys.argv:Path('dy_results.json').write_text(json.dumps(rows,separators=(',',':')))
    else:
        for r,v in zip(rows,study.read('dy_results.json'),strict=True):
            assert r['seed']==v['seed'] and max(abs(a-v['res'][k]) for k,a in r['res'].items())<2.e-9
