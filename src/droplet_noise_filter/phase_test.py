"""Challenge on joint phases absent from calibration. All proper marginals remain uniform."""
import numpy as np,truth,study as sc,echo as e
from roots import Grid
from math import pi
PHASES=(0.,.07,.18,.38,.65,1.,1.36,pi/2)
AMP=.85
def angles(g):
    centers=(((np.arange(g.M)[:,None]>>(np.arange(g.d)*g.bits))&(g.B-1))+.5)/g.B
    return 2*pi*(centers[:,-1]-centers[:,:-1].sum(1))
def weights(g,phi):
    t=angles(g)-phi
    def integral(N):
        k=np.arange(1,N+1)
        a=np.fft.rfft(np.sqrt(1+AMP*np.cos(2*pi*np.arange(2048)/2048))).real/2048
        return (a[0]+2*np.cos(t[:,None]*k)@(a[k]*np.sinc(k/g.B)**g.d))/np.sqrt(g.M)
    w=integral(64);assert max(abs(w-integral(128)))<1.e-13
    return w
def job(ix):
    phi=PHASES[ix];g=Grid(6,2);z=angles(g)
    w=weights(g,phi);c=2*np.cos(z);s=2*np.sin(z);amp=AMP*np.sinc(1/g.B)**g.d
    p=(1+amp*np.cos(z-phi))/g.M
    assert abs(c@p-amp*np.cos(phi))<1.e-12 and abs(s@p-amp*np.sin(phi))<1.e-12
    out=[]
    for n in truth.SIZES:
        for j in range(48):
            seed=1946105783+ix*1000000+n+71*j
            X=truth.data('joint',g,n,seed)
            X[:,-1]=(X[:,-1]+phi/(2*pi))%1.
            emp,_,grad,*_=e.inputs(g,X);sh=e.protected_shifts(g,emp,grad,n);old=e.mix(grad,e.protect(emp,grad,n));q=e.mix(grad,sh);d=e.mix(grad,sh,.25)
            res={}
            for key,v in [('coherent',q),('gradient',grad),('dephased',d),('original',old)]:
                res[key]=float(np.sqrt(1-w@np.sqrt(v)))
                res[key+'_C']=float(c@v);res[key+'_S']=float(s@v)
            res['moved']=np.linalg.norm(np.sqrt(q)-np.sqrt(grad))/np.sqrt(2)
            res['loss']=np.linalg.norm(np.sqrt(e.mix(p,sh))-np.sqrt(p))/np.sqrt(2)
            out.append(dict(seed=seed,case=str(phi),n=n,sh=sh,res=res))
    return out
def report(rows):
    print('Joint 6D, %d fresh. Phase, N, true sine, mean sine (gradient/dephased/coherent), #falsely erased population sine, paired interval vs gradient, vs dephased'%len(rows))
    for phi in PHASES:
        for n in truth.SIZES:
            z=[r for r in rows if r['case']==str(phi) and r['n']==n]
            mean=lambda name:np.mean([r['res'][name] for r in z])
            print('%.4f'%phi,n,'%.6f'%(AMP*np.sinc(.25)**6*np.sin(phi)),
                np.round([mean(k+'_S') for k in ('gradient','dephased','coherent')],6),
                sum(r['res']['loss']>1.e-10 for r in z),np.round(sc.interval(z,'coherent','gradient')*1.e6,2),np.round(sc.interval(z,'coherent','dephased')*1.e6,2))
    for k in ('coherent','dephased','gradient','original'):print(k,np.mean([r['res'][k] for r in rows]))
    print('overall coherent vs gradient',sc.interval(rows,'coherent','gradient'))
if __name__=='__main__':sc.run(job,range(len(PHASES)),'phase_test.json',report)
