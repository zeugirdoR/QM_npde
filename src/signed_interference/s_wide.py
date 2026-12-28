"""20-site exact challenge and wide MPS simulation using the same 24 additional observations."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import sys,time,json
import numpy as np
import signed as s,s_test as ev,study,trials,truth,pairamp as pa,s_tangent
from experiment import H,average,comp
BASE=4609136941
def dephgram(n,a,x):
    # Use E[z_S]=x^|S| prod(cos(2a)) over edges with one end in S.
    c=np.ones((n+1,n+1));i,j=pa.pairs(n);c[i,j]=c[j,i]=np.cos(2*a)
    if abs(c).min()<1.e-6:raise ValueError('Near zero cut factor')
    p=c**(-2);u=x*c.prod(1);u[-1]=1.
    v=u[:,None]*u[None,:]*p
    A=np.r_[n,np.arange(n),i];B=np.r_[n,np.full(n,n),j]
    w=v[A,B];k=len(w);G=np.empty((k,k));Y=p[:,A]*p[:,B]
    for start in range(0,k,96):
        sl=slice(start,start+96);G[sl]=(w[sl,None]*w)*Y[A[sl]]*Y[B[sl]]
    # Correct the overlaps, where the shared site cancels.
    np.fill_diagonal(v,1.)
    for t in range(n):
        a1=np.flatnonzero((A==t)|(B==t));rest=A[a1]+B[a1]-t
        G[np.ix_(a1,a1)]=v[np.ix_(rest,rest)]
    return G
def decode(f,G):
    keep=np.r_[0,np.flatnonzero(f.E>0)+1]
    if len(keep)==len(f.R):return f.decode(G)
    R=f.R[keep]
    return pa.law(np.einsum('ij,ij->j',R,G[np.ix_(keep,keep)]@R))
def evaluate(v,N):
    f=v.f;n=f.n;cfg=ev.policy();x=cfg['net'][0]
    q0,D,a=v.params(cfg['net'])
    q=dict(null=q0,root_match=s.classical(q0,D,a))
    info=dict(norm=float(np.linalg.norm(a)),B=float(f.E.sum()),active=int(sum(f.E>0)))
    if N==20:
        q['exact']=f.from_prob(s.dense(n,a,x)[0])
    t=time.perf_counter()
    q['tangent']=decode(f,s_tangent.gram(n,a,x));info['ms_tan']=1.e3*(time.perf_counter()-t)
    for chi in (8,24):
        t=time.perf_counter();G,d=s.mps(n,a,x,chi)
        k='mps'+str(chi);info['ms'+str(chi)]=1.e3*(time.perf_counter()-t)
        t=time.perf_counter();q[k]=decode(f,G)
        info['read'+str(chi)]=1.e3*(time.perf_counter()-t)
        del G
        info['bound'+str(chi)]=min(1.,2*np.sqrt(info['B']))*ev.bound(n,d)
        if N==20:assert H(q[k],q['exact'])<=info['bound'+str(chi)]+1.e-10
    q['matched']=decode(f,dephgram(n,a,x))
    if N==20:assert H(f.from_prob(s.dense(n,a,x,True)[0]),q['matched'])<1.e-10
    del D
    q0,D,b=v.params(cfg['deph'])
    q['deph']=decode(f,dephgram(n,b,cfg['deph'][0]))
    del D
    q['root']=v.law(cfg['root'],'class')
    return q,info
def job(args):
    r,n=args
    g,X,W,units=s.data(r,n);w=W.mean(0)
    parts,info=zip(*(evaluate(v,n) for v in units))
    q={k:(parts[0][k]+parts[1][k])*.5 for k in parts[0]}
    q.update(ev.controls(g,X))
    ref='exact' if n==20 else 'mps24'
    scores={k:float(np.sqrt(max(0,1-np.sqrt(v)@w))) for k,v in q.items()}
    d={k:float(np.mean([v[k] for v in info])) for k in info[0]}
    for k in ('bound8','bound24'):d[k]=float(np.linalg.norm([v[k] for v in info])/np.sqrt(2))
    for k in ('mps8','mps24','tangent','matched','root_match'):d['H_'+k]=H(q[ref],q[k])
    assert H(q['mps8'],q['mps24'])<=d['bound8']+d['bound24']+1.e-10
    return dict(r,sites=n,info=d,res=scores)
def report(rows):
    excluded=set(study.read('s_excluded.json'))
    if Path('s_results.json').exists():excluded|={r['seed'] for r in study.read('s_results.json')}
    assert len({v['seed'] for v in rows})==24
    for n in (20,78):
        y=[r for r in rows if r['sites']==n];seeds={r['seed'] for r in y}
        assert len(y)==len(seeds)==24 and not seeds&excluded
        ref='exact' if n==20 else 'mps24'
        print(n,'mean median max')
        for k in y[0]['info']:
            v=[r['info'][k] for r in y];print(k,np.mean(v),np.median(v),max(v))
        for name in ('joint','bend','sign12'):
            w=[r for r in y if r['case']==name]
            print(n,name,'max bound',max(r['info']['bound24'] for r in w))
            for k in (ref,'matched','deph','root','tangent','quad','dual'):
                print(k,average(w,k),comp(w,ref,k))
if __name__=='__main__':
    if '--read' in sys.argv:report(study.read('s_wide.json'));sys.exit()
    jobs=[(dict(case=trials.CASES[i][0],seed=BASE+i*1000000+size+277*j,n=size),N) for N in [20,78] for i in [3,5,8] for size in truth.SIZES for j in range(4)]
    with ProcessPoolExecutor(5) as pool:rows=list(pool.map(job,jobs))
    report(rows)
    if '--save' in sys.argv:Path('s_wide.json').write_text(json.dumps(rows))
    else:
        for r,t in zip(rows,study.read('s_wide.json'),strict=True):
            assert r['seed']==t['seed'] and max(abs(a-t['res'][k]) for k,a in r['res'].items())<1.e-8
