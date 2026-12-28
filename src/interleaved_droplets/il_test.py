"""Frozen controls and unconditional measurement. Uses true laws only for evaluation."""
import json,sys,time,study,numpy as np
from functools import lru_cache
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from experiment import comp,average
import il_data as ds,il_linear,interleaved as il,op,op_pinch,op_direct,hm_graph,dynamic as dy,memory as hm,signed as sg,twopop as tp,s_test
SHOTS=(1024,16384,262144,1048576,16777216)
@lru_cache(None)
def cfg():return study.read('il_policy.json')
def H(u,v):return float(np.linalg.norm(np.sqrt(u)-np.sqrt(v))/np.sqrt(2))
def classical(X):
    return tp.normalize((X.v@X.v)*X.r**2+X.s**2+2*X.a[0]*np.cos(.55)**3*X.r*X.s)
def unit(v,part):
    big=part=='large';F,u,s,_=op.hm.rc.make(v,il.P)
    X=hm.Data(F,u,s);p=cfg();a,b,n=p['net']
    M=il.Joint(X)
    law=M.out(a,b,n);A,B=M.marginal()
    B0=np.einsum('ij,ij->j',M.x,M.x)
    off=op_direct.law(X,il.THETA)
    out=dict(net=law,off=off,damp=classical(X),zero=X.r**2,legacy_pinch=op_pinch.law(X))
    for sign,tag in [((1,-1),'pm'),((-1,1),'mp'),((-1,-1),'mm')]:
        out[tag]=M.out(sign[0]*a,sign[1]*b,n)
    out['even']=(out['net']+out['pm']+out['mp']+out['mm'])/4
    out['flip']=(out['net']+out['pm'])/2
    out['pop']=M.out(a,b,n,True)
    out['pop_opt']=M.out(*p['pop'],prob=True)
    out['even_opt']=off if p['even'][:2]==[0.,0.] else M.channels(*p['even'])['even']
    approx,bound,rho=il_linear.approximate(X,p['net'],2)
    out['linear']=approx
    assert H(law,approx)<=bound+1.e-10
    info=dict(TVa=.5*abs(A-off).sum(),TVb=.5*abs(B-B0).sum(),Hoff=H(A,off),Hlinear=H(A,approx),bound=bound,rho=rho,E=len(tp.axis(v,.93).U))
    if not big:
        for k in ['aligned','shifted']:out[k]=M.out(*p[k])
        out['once']=M.out(a,b,1)
        for name,pair in [('strong',(.12,.12,2)),('deep',(.12,.12,max(2,F.m//2))),('fixed_total',(a*2/max(2,F.m//2),b*2/max(2,F.m//2),max(2,F.m//2)))]:
            channels=M.channels(*pair)
            for k in ('net','even','pop','flip'):out[name+('' if k=='net' else '_'+k)]=channels[k]
        M.out(.12,.12,2);As,Bs=M.marginal()
        info.update(strong_TVa=.5*abs(As-off).sum(),strong_TVb=.5*abs(Bs-B0).sum())
    return out,info
def job(row):
    part=row['part'];g,X,W,folds=ds.data(row);w=W.mean(0)
    parts,info=zip(*(unit(v,part) for v in folds))
    q={k:np.mean([p[k] for p in parts],0) for k in parts[0]}
    q.update(s_test.controls(g,X))
    if part=='main':
        rng=np.random.default_rng(row['seed']+297943)
        for k in ['net','even','pop']:
            for n in SHOTS:q[k+str(n)]=sum(rng.multinomial(n//len(folds),p[k],size=5) for p in parts)/n
    res={k:float(np.mean(np.sqrt(np.maximum(0.,1.-np.sqrt(tp.normalize(v))@w)))) for k,v in q.items()}
    raw=lambda y:np.sqrt(np.maximum(0.,1.-W@np.sqrt(y)))
    num={k:(raw(q['net'])-raw(q[k])).tolist() for k in ('even','flip','off','pop','dual','linear')}
    return dict(row,res=res,integration=num,Hlin=H(q['net'],q['linear']),info=info)
def report(rows):
    part=rows[0]['part'];big=part=='large';seeds={r['seed'] for r in rows}
    avoid=set(study.read('il_excluded.json'))
    for k in ['main','rep','large']:
        if k!=part:avoid.update(x['seed'] for x in ds.jobs(k))
    assert len(seeds)==len(rows)==len(ds.jobs(part)) and not seeds&avoid
    for stress in (False,True):
        w=[z for z in rows if z['case'].startswith('sign')==stress]
        print('HIGHER' if stress else 'ORDINARY',len(w),'mean H, net minus other, paired interval W/T/L')
        for k in w[0]['res']:
            if any(k.endswith(str(n)) for n in SHOTS):continue
            print(k,'%.12f'%average(w,k),*comp(w,'net',k))
        if not big:
            for a in ('strong','deep','fixed_total'):
                for b in ('off',a+'_even',a+'_flip',a+'_pop'):print('effect',a,b,study.interval(w,a,b))
        if part=='main':
            for n in SHOTS:
                keys=[k+str(n) for k in ('net','even','pop')]
                print('shots',n,*[average(w,k) for k in keys],study.interval(w,keys[0],keys[1]))
        for k in w[0]['info'][0]:
            z=np.array([p[k] for v in w for p in v['info']]);print('fold',k,z.mean(),z.max(),sum(z>1.e-12),len(z))
        print('pooled Hlin',np.mean([r['Hlin'] for r in w]),max(r['Hlin'] for r in w))
        for k in w[0]['integration']:print('quadrature se',k,np.std(np.mean([r['integration'][k] for r in w],0),ddof=1)/np.sqrt(8))
        for case in sorted(set(z['case'] for z in w)):
            u=[z for z in w if z['case']==case]
            print(case,'net off even pop pop_opt dual quad', *[average(u,j) for j in ('net','off','even','pop','pop_opt','dual','quad')])
if __name__=='__main__':
    part='large' if '--large' in sys.argv else ('rep' if '--rep' in sys.argv else 'main')
    path='il_'+part+'.json'
    if '--read' in sys.argv:report(study.read(path));sys.exit()
    rows=[];t=time.perf_counter()
    with ProcessPoolExecutor(5 if part=='large' else 10) as pool:
        for row in pool.map(job,ds.jobs(part)):
            rows.append(row)
            if len(rows)%(2 if part=='large' else 48)==0:print(len(rows),'elapsed',round(time.perf_counter()-t,1),flush=True)
    report(rows)
    if '--save' in sys.argv:Path(path).write_text(json.dumps(rows,separators=(',',':')))
    else:
        for r,v in zip(rows,study.read(path),strict=True):
            assert r['seed']==v['seed'] and max(abs(a-v['res'][k]) for k,a in r['res'].items())<2.e-9
