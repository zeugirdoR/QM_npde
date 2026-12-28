"""Freeze ideal and low-budget policies before new data."""
from xc import *
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import xc_data as ds,sys,time
def candidates():
    for L in [2,0]:
        for a in [.008,.02,.04,.06,.075,.10,.18,.30,.48,.65,.80,1.12,1.42,1.50,1.55]:
            for u in [0.,1.,3.]:
                for k in [0.,.35,1.]:
                    yield Spec('bank',a,k,u,L)
    for r in [.005,.025,.08,.16,.30,.5]:
        for u in [0.,1.,3.]:
            yield Spec('cross',r,0,u)
            for t in [.01,.1,.35,.5]:
                yield Spec('walk',r,t,u)
        yield Spec('coord',r,0,0)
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
        for _ in range(29):
            m=(a+b)/2
            if deriv(m)>0:a=m
            else:b=m
        l=(a+b)/2
    return [float(loss(l)),float(l),float(loss(1.))]
def evaluate(s):
    out=defaultdict(dict)
    modes=['cs','cz','mid','deph'] if s.mode=='bank' else [s.mode]
    for g,(n,p,w) in data.items():
        for key,T in bank(g,s,modes).items():out[key][g]=exact(p,T)
        if s.mode=='bank' and s.k:
            for key in ['localz','locals']:out[key][g]=local_exact(p,g,replace(s,mode=key))
    answers=[]
    for key,est in out.items():
        values={};rng=np.random.default_rng(7034911)
        for n in ds.SIZES:
            pp=[];qq=[];ww=[];nd=0;shots=[]
            for g,(ns,p,w) in data.items():
                ix=ns==n;nd+=ix.sum();q=est[g][ix].clip(min=0);q/=q.sum(1)[:,None]
                pp.append(p[ix].ravel());ww.append(w[ix].ravel());qq.append(q.ravel())
                shots.extend([rng.multinomial(1024,row,size=4).T.ravel()/1024 for row in q])
            P,Q,W=map(np.concatenate,[pp,qq,ww])
            values[str(n)]=[opt(P,Q,W,nd),opt(np.repeat(P,4),np.concatenate(shots),np.repeat(W,4),4*nd)]
        answers.append((asdict(replace(s,mode=key)),values))
    return answers
def groups(s):
    dep='shallow' if s.depth else 'deep'
    if s.mode in ['cs','cz']:
        return (['net',dep,s.mode,dep+'_'+s.mode] if s.k else ['vertical','vertical_'+dep])
    if s.mode in ['deph','mid']:return [s.mode,dep+'_'+s.mode] if s.k else []
    if s.mode.startswith('local'):return ['local',dep+'_local']
    return [s.mode]
def select(db):
    policy={}
    for idx,label in enumerate(['ideal','small']):
        policy[label]={}
        for n in map(str,ds.SIZES):
            choices=defaultdict(list)
            for d,v in db:
                loss,l,full=v[n][idx]
                for key in groups(Spec(**d)):
                    choices[key].append([loss,d,l])
                    choices['full_'+key].append([full,d,1.])
            row=policy[label][n]={}
            for k,vals in sorted(choices.items()):
                val,d,l=min(vals,key=lambda t:t[0]);row[k]=[d,l]
                if not k.startswith('full_') or k in ['full_net','full_cross','full_deph','full_shallow']:print(label,n,k,round(val,9),Spec(**d),round(l,8))
    return policy
if __name__=='__main__':
    f=Path('xc_development.json');pf=Path('xc_policy.json')
    if '--read' in sys.argv:db=json.loads(f.read_text())
    else:
        start=time.time();db=[]
        with ProcessPoolExecutor(7,initializer=setup) as pool:
            for i,v in enumerate(pool.map(evaluate,candidates())):
                db.extend(v)
                if i%30==0:print(i,round(time.time()-start,2),flush=True)
    rules=select(db)
    if '--save' in sys.argv:
        f.write_text(json.dumps(db));pf.write_text(json.dumps(rules,indent=1))
    else:
        ref=json.loads(pf.read_text())
        for label,group in rules.items():
            for n,row in group.items():
                for k,(d,l) in row.items():
                    assert ref[label][n][k][0]==d and abs(l-ref[label][n][k][1])<1e-6,(label,n,k)
