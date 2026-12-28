"""Offline calibration on synthetic training families. Distributed across settings."""
from pairs import *
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import pair_data as ds, sys,time
from dataclasses import replace
def candidates():
    for a in [.055,.12,.22,.36,.55,.70,np.pi/4,1.05,1.42]:
        for u in [0.,1.,2.,4.]:
            for dep in [1,3,0]:
                for phase in [1,2]:
                    yield Spec('quantum',a,u,dep,phase)
                yield Spec('mid',a,u,dep)
                if dep!=1:yield Spec('deph',a,u,dep)
            for phase in [1,2]:yield Spec('marg',a,u,1,phase)
    for a in [.01,.03,.08,.16,.28,.4,.5]:
        for u in [0.,.5,1.,2.,3.,4.,8.]:yield Spec('cross',a,u)
        yield Spec('coord',a)
def load_data():
    groups=defaultdict(list)
    for r in ds.jobs('dev'):
        g,X,W=ds.data(r);groups[g].append((r['n'],g.counts(X)/len(X),W.mean(0)))
    return {g:tuple(map(np.array,zip(*obs))) for g,obs in groups.items()}
def setup():
    global data
    data=load_data()
def opt(P,Q,W,nd):
    delta=Q-P
    def deriv(l):return np.sum(W*delta/np.sqrt(np.maximum(1e-35,P+l*delta)))
    def loss(l):return 4*(1-np.sum(W*np.sqrt(np.maximum(0.,blend(P,Q,l))))/nd)
    if deriv(0)<=0:l=0.
    elif deriv(1)>=0:l=1.
    else:
        a,b=0.,1.
        for _ in range(32):
            m=(a+b)/2
            if deriv(m)>0:a=m
            else:b=m
        l=(a+b)/2
    return [float(loss(l)),float(l),float(loss(1.))]
def evaluate(s):
    outputs={g:Law(g,s).exact(p) for g,(ns,p,w) in data.items()}
    vals={}
    for n in ds.SIZES:
        pp=[];qq=[];ww=[];nd=0
        for g,(ns,p,w) in data.items():
            ix=ns==n;nd+=ix.sum()
            pp.append(p[ix].ravel());ww.append(w[ix].ravel());qq.append(outputs[g][ix].ravel())
        vals[str(n)]=opt(*map(np.concatenate,[pp,qq,ww]),nd)
    return [s.params(),vals]
def select(db):
    rules={}
    for n in map(str,ds.SIZES):
        goals=defaultdict(list)
        for dscr,v in db:
            s=Spec(**dscr);name=s.mode
            if name=='quantum':keys=['echo',('cz' if s.phase==2 else 'cs'),('one' if s.depth==1 else 'repeat' if s.depth==3 else 'deep')]
            elif name=='mid' and s.depth==1:keys=['deph','mid']
            else:keys=[name]
            loss,l,full=v[n]
            for k in keys:goals[k].append((loss,dscr,l));goals['full_'+k].append((full,dscr,1.))
        rules[n]={}
        for k,v in sorted(goals.items()):
            loss,d,l=min(v,key=lambda r:r[0]);rules[n][k]=[d,l]
            print(n,k,round(loss,9),Spec(**d),round(l,8))
    return rules
if __name__=='__main__':
    f=Path('pair_development.json');pf=Path('pair_policy.json')
    if '--read' in sys.argv:db=json.loads(f.read_text())
    else:
        start=time.time()
        with ProcessPoolExecutor(7,initializer=setup) as pool:
            db=[]
            for v in pool.map(evaluate,candidates(),chunksize=5):
                db.append(v)
                if len(db)%100==0:print(len(db),round(time.time()-start,1),flush=True)
    rules=select(db)
    if '--save' in sys.argv:
        f.write_text(json.dumps(db));pf.write_text(json.dumps(rules,indent=1))
    else:
        ref=json.loads(pf.read_text())
        for n,row in rules.items():
            for k,(d,l) in row.items():
                assert ref[n][k][0]==d and abs(l-ref[n][k][1])<1e-6
