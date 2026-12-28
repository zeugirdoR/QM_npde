"""Choose parameters for each sample size before testing. No measured bit affects the circuit."""
from mh import *
import mh_data as ds, mh_local, model
from collections import defaultdict
import sys,time
A=[.0125,.025,.055,.10,.18,.22,.28,.34,.4,.55,.73,.94,1.16,1.40,1.65,2.,2.45,3.15]
T=[.04,.075,.125,.20,.325,.55,.8,1.1,1.45,1.9,2.4,np.pi]
SW=[.001,.003,.01,.02,.04,.08,.16,.25,.35,.5]
ST=[0.,.5,1.,2.,3.,4.,6.,10.]
def stacks():
    groups=defaultdict(list)
    for r in ds.jobs('dev'):
        g,X,W=ds.data(r)
        groups[g].append((r['n'],g.counts(X)/len(X),model.pilot(g,X)[1],W.mean(0)))
    return {g:tuple(map(np.array,zip(*rows))) for g,rows in groups.items()}
def calc(z):
    n=np.concatenate([np.repeat(v[0],g.M) for g,v in z.items()])
    flat=lambda i:np.concatenate([v[i].ravel() for v in z.values()])
    w=flat(3)
    return [(k,n==k,w[n==k],flat(1)[n==k],flat(2)[n==k]) for k in ds.SIZES]
def optimum(p,q,w,nd):
    diff=q-p
    def der(t):return (w/np.sqrt(np.maximum(p+t*diff,1e-35)))@diff
    def val(t):return float(4.*(1.-np.sqrt(np.maximum(p+t*diff,0.))@w/nd))
    if der(0.)<=0:l=0.
    elif der(1.)>=0:l=1.
    else:
        lo=0.;hi=1.
        for j in range(30):
            x=(lo+hi)*.5
            if der(x)>0:lo=x
            else:hi=x
        l=.5*(lo+hi)
    return float(l),val(l)
def train():
    z=stacks();ctx=calc(z)
    nd={k:sum(sum(v[0]==k) for v in z.values()) for k in ds.SIZES}
    scores=defaultdict(lambda:defaultdict(list))
    def evaluate(key,a,t,mats):
        for ix in ([1,2] if key in ['net','free','pop','pinch','local','smooth'] else [1]):
            name=key if ix==1 else 'pilot_'+key
            vals=[]
            for g,record in z.items():
                p=record[ix]
                if key=='local':y=mh_local.local(p,g.bits,a,t,g.m)
                else:
                    K=mats[g]
                    y=p@K.T if K.ndim==2 else flip(p,K)
                assert y.min()>-1e-12 and np.max(abs(y.sum(axis=1)-1))<1e-10
                vals.append(y.ravel())
            q=np.concatenate(vals)
            for k,ids,w,p,h in ctx:
                lam,loss=optimum(p if ix==1 else h,q[ids],w,nd[k])
                scores[str(k)][name].append([loss,a,t,lam])
                if key in ('net','pop','free','pinch','local') and ix==1:
                    full=float(4.*(1.-np.sqrt(np.maximum(q[ids],0.))@w/nd[k]))
                    scores[str(k)]['full_'+key].append([full,a,t,1.])
    for a in A:
        V={g:launch(g,a) for g in z}
        evaluate('pinch',a,0.,{g:midpoint(V[g]) for g in z})
        evaluate('second',a,0.,{g:second(g,a,V[g])[0] for g in z})
        evaluate('pop',a,0.,{g:rates(g,'pop',a,0.) for g in z})
        for t in T:
            K={g:kernel(g,a,t,V[g]) for g in z}
            evaluate('net',a,t,K)
            evaluate('product',a,t,{g:marginal_rates(K[g]) for g in z})
            evaluate('free',a,t,{g:rates(g,'free',a,t) for g in z})
            evaluate('local',a,t,None)
        print('calibrated',a,flush=True)
    for a in SW:
        for t in ST:
            rate={g:rates(g,'smooth',a,t) for g in z}
            evaluate('smooth',a,t,rate)
            if a==.5 and t==0:evaluate('uniform',a,t,rate)
    return scores
def summary(scores):
    policy={}
    for n,values in scores.items():
        print('n',n);policy[n]={}
        for k,lst in values.items():
            y=min(lst)
            policy[n][k]=y[1:]
            print(k,'I %.10g a %.4g t %.5g lam %.8g'%tuple(y))
    return policy
if __name__=='__main__':
    path=Path('mh_development.json')
    scores=json.loads(path.read_text()) if '--read' in sys.argv else train()
    p=summary(scores)
    if '--save' in sys.argv:
        path.write_text(json.dumps(scores));Path('mh_policy.json').write_text(json.dumps(p,indent=2))
    else:
        ref=json.loads(Path('mh_policy.json').read_text())
        for n,values in p.items():
            for k,v in values.items():assert np.allclose(v,ref[n][k],atol=1e-6,rtol=0.),(k,v,ref[n][k])
