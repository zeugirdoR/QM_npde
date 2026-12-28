"""Joint and independent test sets. Truth appears only in scoring."""
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path
import numpy as np,json,sys,time
import op,op_tune as dev,hm_graph,dynamic as dy,memory as hm,signed as sg,twopop as tp,study,trials,s_test,truth,recombine as rc
from experiment import comp,average
SHOTS=(1024,16384,262144,1048576,16777216)
@lru_cache(None)
def policy():return study.read('op_policy.json')
def unit(v,count,full):
    ax=tp.axis(v,.93);b=tp.target(v,0);F=dy.Frame(ax.r)
    vs,ss=dy.seed(ax,b,op.P[0]);u,s=vs[0],ss[0]
    X=hm.Data(F,u,s)
    net=op.poly(X);hist=op.poly(X,'history')
    out=dict(net=net,history=hist)
    if full:out['pinch']=op.poly(X,'pinch')
    for degree in (1,2):
        z,rho=op.sparse_poly(X,degree)
        out['sparse'+str(degree)]=z
        out['rho'+str(degree)]=rho
    r=ax.r
    out['damp']=tp.normalize((u@u)*r*r+s*s+2*(u@r)*np.cos(.55)**3*r*s)
    out['zero']=r*r
    out['root']=tp.classical(ax,b,.01,.5)
    out['deph_old']=rc.laws(F,u,s,[.35,1.2,0.,-2.8],False)['deph'][0]
    out['mass']=X.w[2:]@X.w[2:]
    out['E']=len(ax.U)
    return out
def evaluate(units,count,full,rng):
    p=policy();get=lambda k:p[k+('2' if count==2 else '')]
    t=get('net');d={k:np.mean([x[k] for x in units],0) for k in units[0]}
    val=lambda k,angle,twirl=False:op.evaluate(d[k],angle,twirl)
    q=dict(net=val('net',t),off=val('net',0.),reverse=val('net',-t),
         twirl=val('net',t,True),twirl_opt=val('net',get('twirl'),True),
         history=val('history',t),history_opt=val('history',get('history')),
         strong=val('net',.35),strong_twirl=val('net',.35,True),strong_hist=val('history',.35),
         broad=val('net',np.pi/4),broad_twirl=val('net',np.pi/4,True),broad_hist=val('history',np.pi/4))
    if full:
        q.update(pinch=val('pinch',t),pinch_opt=val('pinch',get('pinch')),strong_pinch=val('pinch',.35))
    for k in ('damp','zero','root','deph_old'):q[k]=d[k]
    H=lambda a,b:float(np.linalg.norm(np.sqrt(a)-np.sqrt(b))/np.sqrt(2.))
    info=dict(mass=d['mass'],E=[x['E'] for x in units])
    for k,angle in [('net',t),('strong',.35),('broad',np.pi/4)]:
        info[k+'_H_off']=H(q[k],q['off']);info[k+'_TV_off']=.5*abs(q[k]-q['off']).sum()
        assert info[k+'_H_off']**2 <= (1.-np.cos(angle))*d['mass']+1.e-11
        for degree in ('1','2'):
            name=k+'_sparse'+degree;q[name]=val('sparse'+degree,angle)
            info[name]=H(q[k],q[name]);info['rho'+degree]=d['rho'+degree]
            assert info[name]**2<=d['rho'+degree]+1.e-11
    if full and count==8:
        for k in ('net','twirl','history'):
            a=np.array([op.evaluate(z['history' if k=='history' else 'net'],t,k=='twirl') for z in units])
            for n in SHOTS:
                q[k+str(n)]=sum(rng.multinomial(n//count,v,size=5) for v in a)/n
    return q,info
def job(row):
    full=row['part']=='main'
    g,X,W,folds=dev.folds_for(row,8);w=W.mean(0)
    rng=np.random.default_rng(row['seed']+75477)
    q=s_test.controls(g,X);inf={}
    for count in ([8,2] if full else [8]):
        units=[unit(v,count,full) for v in (folds if count==8 else sg.split(g,X))]
        pred,info=evaluate(units,count,full,rng);prefix='' if count==8 else 'two_'
        q.update({prefix+k:v for k,v in pred.items()});inf[str(count)]=info
    loss=lambda v:np.sqrt(np.maximum(0.,1.-np.sqrt(tp.normalize(v))@w))
    res={k:float(np.mean(loss(z))) for k,z in q.items()}
    raw=lambda p:np.sqrt(np.maximum(0.,1.-W@np.sqrt(p)))
    num={k:(raw(q['net'])-raw(q[k])).tolist() for k in ('twirl','off','history','damp','dual')}
    return dict(row,res=res,info=inf,integration=num)
def report(rows):
    seeds={r['seed'] for r in rows}
    assert len(seeds)==len(rows)==384 and not seeds&set(study.read('op_excluded.json'))
    full=rows[0]['part']=='main'
    if not full:assert not seeds&{r['seed'] for r in study.read('op_main.json')}
    for stress in (False,True):
        w=[r for r in rows if r['case'].startswith('sign')==stress]
        print('STRESS' if stress else 'ORDINARY',len(w),'H, coherent minus other, 95% interval, W/T/L')
        for k in w[0]['res']:
            if any(k.endswith(str(n)) for n in SHOTS):continue
            print(k,'%.12f'%average(w,k),*comp(w,'two_net' if k.startswith('two_') else 'net',k))
        for pre in (['','two_'] if full else ['']):
            for a in ['strong','broad']:
                for b in ['off',a+'_twirl',a+'_hist','dual','damp']:
                    print('direct',pre+a,b,study.interval(w,pre+a,(pre if b!='dual' else '')+b))
        if full:
            print('eight minus two',study.interval(w,'net','two_net'))
            for n in SHOTS:
                keys=[k+str(n) for k in ('net','twirl','history')]
                print('shots',n,*[average(w,k) for k in keys],study.interval(w,keys[0],keys[1]))
        for k in w[0]['info']['8']:
            if k=='E':continue
            v=np.array([r['info']['8'][k] for r in w]);print('info',k,v.mean(),v.max())
        for k in w[0]['integration']:print('quadrature SE',k,np.std(np.mean([r['integration'][k] for r in w],0),ddof=1)/np.sqrt(8))
def jobs(part):
    base=14379205916 if part=='main' else 15161712816
    return [dict(case=trials.CASES[i][0],seed=base+i*1000000+n+557*j,n=n,part=part) for i in range(9) for n in truth.SIZES for j in range(24 if i<6 else 16)]
if __name__=='__main__':
    part='rep' if '--rep' in sys.argv else 'main';path='op_'+part+'.json'
    if '--read' in sys.argv:report(study.read(path));sys.exit()
    rows=[];tic=time.perf_counter()
    with ProcessPoolExecutor(12) as pool:
        for r in pool.map(job,jobs(part),chunksize=1):
            rows.append(r)
            if len(rows)%48==0:print(len(rows),round(time.perf_counter()-tic,1),flush=True)
    report(rows)
    if '--save' in sys.argv:Path(path).write_text(json.dumps(rows,separators=(',',':')))
    else:
        for r,v in zip(rows,study.read(path),strict=True):
            assert r['seed']==v['seed'] and max(abs(a-v['res'][k]) for k,a in r['res'].items())<2.e-9
