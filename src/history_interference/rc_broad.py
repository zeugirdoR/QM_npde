"""Supplementary high-participation test. Uses the primary observations with no new tuning."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import sys,json
import numpy as np
import signed as sg,twopop as tp,dynamic as dy,recombine as rc,study
from experiment import comp,average
SETTINGS={'selected':(.35,1.2,-.075,1.7),'balanced':(np.pi/4,0.,np.pi/4,0.),'broad':(np.pi/4,.17,np.pi/4,-.23)}
def counts(m,p):
    x=dy.paths(m,*p[:2],m)[0]*dy.paths(m,*p[2:],m)[0]
    w=x*x;w/=w.sum()
    return 1./(w@w),w.max()
def job(row):
    g,X,W,folds=sg.data(row);w=W.mean(0)
    qs=[]
    for v in folds:
        F,u,s,_=rc.make(v,[1.55,*SETTINGS['selected']]);out={}
        for k,p in SETTINGS.items():
            q=rc.laws(F,u,s,p,extra=False)
            out[k]=q['net'][0];out[k+'_pin']=q['deph'][0]
            if k=='balanced':
                a,h=dy.fields(F,u,s)
                # B-output labels = k exactly. The reference row is still a.
                var=h*h
                for j in reversed(range(F.m)):
                    b=1<<j;l=slice(0,None,b*2);r=slice(b,None,b*2)
                    c2=F.c[r]**2;s2=F.s[r]**2
                    var[l],var[r]=c2*var[l]+s2*var[r],s2*var[l]+c2*var[r]
                check=F.r**2*(a@a)+var+2*F.r*F.apply(a*h,True)
                assert max(abs(check-out[k]))<1.e-11
        qs.append(out)
    res={k:float(np.sqrt(max(0.,1.-np.sqrt((qs[0][k]+qs[1][k])*.5)@w))) for k in qs[0]}
    assert abs(res['selected']-row['res']['net'])<1.e-10
    return dict(case=row['case'],n=row['n'],seed=row['seed'],res=res)
def report(rows):
    print('Return-path effective counts and largest probability share')
    for m in (4,8,12):
        for k,p in SETTINGS.items():print(m,k,*counts(m,p))
    for stress in (False,True):
        w=[r for r in rows if r['case'].startswith('sign')==stress]
        print('Higher order' if stress else 'Ordinary',len(w))
        for k in SETTINGS:print(k,average(w,k),average(w,k+'_pin'),*comp(w,k,k+'_pin'),'vs selected',*comp(w,k,'selected'))
if __name__=='__main__':
    if '--read' in sys.argv:report(study.read('rc_broad.json'));sys.exit()
    with ProcessPoolExecutor(6) as pool:rows=list(pool.map(job,study.read('rc_results.json'),chunksize=3))
    report(rows)
    if '--save' in sys.argv:Path('rc_broad.json').write_text(json.dumps(rows,separators=(',',':')))
    else:
        for r,v in zip(rows,study.read('rc_broad.json'),strict=True):
            assert r['seed']==v['seed'] and max(abs(a-v['res'][k]) for k,a in r['res'].items())<2.e-9
