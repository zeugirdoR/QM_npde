"""Exploratory depth selection on the same 320 trials. Exact marginal only."""
import json,time
from pathlib import Path
from collections import Counter
import numpy as np
import memory as mm, bath, truth, analyze,fast_control
from roots import Grid,validation_loss
DEPTHS=(1,2,4,8,12)

def evolve(g,basis,c,s,depths):
    t=np.sqrt(1.-s*s)
    w=mm.PHASE
    a=np.array([s,np.zeros_like(s)],complex)
    b=np.array([t,np.zeros_like(s)],complex)
    for j in range(max(depths)):
        delta=mm.KICK*(1+.25*np.sin(j))
        a=w*a
        b=np.cos(delta)*b-1j*np.sin(delta)*b[::-1]
        dot=(w-1)*(s*a+t*b)
        a+=s*dot
        b+=t*dot
        if j+1 in depths:
            q=sum(abs(bath.F(g,basis,c*u,True))**2 for u in a)
            q+=bath.diagonal(g,basis,np.sum(abs(c*b)**2,axis=0))
            q+=2*mm.cross(g,basis,c*b[0]*(c*b[1])[::-1].conj()).real
            assert abs(q.sum()-1)<1.e-10 and q.min()>-1.e-12
            yield j+1,np.maximum(q,0.)

def path(g,n,only=None):
    pilot=bath.pilot(n)
    if only is None or only[0]=='none':yield ('none',0.,0),pilot**2
    for basis in bath.BASES:
        if only and basis!=only[0]:continue
        c=bath.F(g,basis,pilot)
        for cut in bath.CUTOFFS:
            if only and cut!=only[1]:continue
            s=bath.survival(abs(c)**2,bath.exposure(g,n.sum(),cut))
            for dep,q in evolve(g,basis,c,s,(only[2],) if only else DEPTHS):
                yield (basis,cut,dep),q

def fit(g,X):
    tr,va,n=g.split(X)
    wins={j:(np.inf,None) for j in (0,)+DEPTHS}
    for key,q in path(g,tr):
        loss=validation_loss(q,va)
        for j in (wins.keys() if key[2]==0 else (0,key[2])):
            if loss<wins[j][0]:wins[j]=loss,key
    chosen=wins[0][1]
    q=next(path(g,n,chosen))[1]
    return q,chosen,{k:v[1] for k,v in wins.items()},n

def run():
    out=[]
    rows=analyze.read()
    for law,d,b in truth.CASES:
        g=Grid(d,b);W=truth.continuous_weights(law,g)
        for r in [x for x in rows if x['law']==law]:
            X=truth.data(law,g,r['N'],r['seed'])
            start=time.perf_counter_ns();q,choice,keys,n=fit(g,X)
            elapsed=(time.perf_counter_ns()-start)*1e-6
            scores={'tuned':truth.assess(q,W)}
            scores['tuned']['ms']=elapsed
            start=time.perf_counter_ns();baseline=fast_control.fit(g,X)
            cpu=(time.perf_counter_ns()-start)*1e-6
            scores['fast']=truth.assess(baseline,W);scores['fast']['ms']=cpu
            for j in DEPTHS:
                scores[str(j)]=truth.assess(next(path(g,n,keys[j]))[1],W)
            assert abs(scores['1']['H']-r['scores']['memory']['H'])<1.e-11
            assert abs(scores['fast']['H']-r['scores']['fast']['H'])<1.e-11
            out.append(dict(law=law,seed=r['seed'],cohort=r['cohort'],N=r['N'],choice=choice,scores=scores))
        print('Completed',law,len(out),flush=True)
        Path('depth.json').write_text(json.dumps(out,indent=1))
    report(out)
def report(out):
    for group in ['main','stress']:
        rows=[x for x in out if x['cohort']==group]
        print(group,'depth selection',Counter(r['choice'][2] for r in rows))
        print('Means',[(k,analyze.vec(rows,k).mean()) for k in rows[0]['scores']])
        print('Tuned minus fast',analyze.stat(rows,'tuned','fast'),'tuned minus 1',analyze.stat(rows,'tuned','1'))
        print('Median CPU ms',[(k,np.median(analyze.vec(rows,k,'ms'))) for k in ['tuned','fast']])
        acc=analyze.vec(rows,'tuned')<analyze.vec(rows,'fast')
        speed=analyze.vec(rows,'tuned','ms')<analyze.vec(rows,'fast','ms')
        print('Accuracy, runtime and joint wins',sum(acc),sum(speed),sum(acc&speed))
if __name__=='__main__':run()
