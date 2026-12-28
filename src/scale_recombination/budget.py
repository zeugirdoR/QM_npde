"""Readout sensitivity with the stronger pilot. No use of the truth for choosing gains."""
import sys,json,time
import numpy as np
from pathlib import Path
import scales as sc,truth,strong,study
from roots import Grid
RATIOS=[16,128,1024,8192]
def trial(g,W,r):
    seed=r['seed'];X=truth.data(r['case'],g,r['n'],seed)
    p,q,rule,tr,va,n=strong.split(g,X)
    A=strong.laws(g,p,tr);B=strong.laws(g,q,n)
    h=va/va.sum()
    H=lambda y:truth.assess(y,W)['H']
    base=H(q);assert abs(base-r['res']['selector'])<1.e-10
    res=dict(selector=base,ideal=r['res']['exact']);active={};jobs={}
    for ratio in RATIOS:
        L=ratio*g.M;hf=[];hk=[];choices=[];jb=[]
        rng=np.random.default_rng(seed+788294 if ratio==16 else seed+128003*ratio)
        rng2=np.random.default_rng(seed+130223*ratio)
        for i in range(6):
            C=np.stack([rng.multinomial(L,y)/L for y in A])
            score=sc.score(C,h);j=int(np.argmin(score))
            z=rng.multinomial(L,B[j])/L;hf.append(H(z))
            # If the bypass is selected, both its validation law and its output are already known.
            score[0]=sc.score(A[0],h);k=int(np.argmin(score));choices.append(k)
            hk.append(base if not k else H(z if j==k else rng2.multinomial(L,B[k])/L))
            jb.append((len(A)-1+int(k>0))*L)
        key=str(ratio);res['full'+key]=np.mean(hf);res['hybrid'+key]=np.mean(hk)
        active[key]=sum(k>0 for k in choices);jobs[key]=np.mean(jb)
    assert abs(res['full16']-r['res']['measured'])<1.e-10
    return dict(case=r['case'],seed=seed,n=r['n'],res=res,active=active,shots=jobs)
def summary(rows):
    for f in rows[0]['res']:
        print(f,round(np.mean([r['res'][f] for r in rows]),8),study.interval(rows,f,'selector'))
    for z in rows[0]['active']:
        print('hybrid',z,'active fits',sum(r['active'][z] for r in rows),'of',len(rows)*6,'mean shots',round(np.mean([r['shots'][z] for r in rows])))
if __name__=='__main__':
    path=Path('budget.json')
    if '--read' in sys.argv:summary(json.loads(path.read_text()));sys.exit()
    src=json.loads(Path('strong.json').read_text());out=[];t=time.time()
    for c,d,b in truth.CASES:
        g=Grid(d,b);W=truth.continuous_weights(c,g)
        for r in src:
            if r['case']==c:out.append(trial(g,W,r))
        print(c,len(out),round(time.time()-t,2),flush=True)
    summary(out)
    if '--save' in sys.argv:path.write_text(json.dumps(out,separators=(',',':')))
    else:
        old=json.loads(path.read_text());assert len(out)==len(old)
        for r,s in zip(out,old):
            assert r['seed']==s['seed'] and r['active']==s['active']
            assert max(abs(s['res'][k]-v) for k,v in r['res'].items())<1.e-10
