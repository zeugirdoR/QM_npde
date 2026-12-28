"""Detection-limit test. Synthetic populations only, no refitting of the hyperparameters."""
import numpy as np
import echo as e, study as sc
from roots import Grid
from safe_phase import angles
PHI=.45
AMPLITUDES=(0.,.08,.20,.36,.60,.85)
def draw(g,n,amp,seed):
    rng=np.random.default_rng(seed);x=rng.random((n,g.d));u=x[:,-1].copy()
    lo=np.zeros(n);hi=np.ones(n)
    for i in range(52):
        z=(lo+hi)/2
        a=z+amp*np.sin(2*np.pi*z)/(2*np.pi)<u
        lo=np.where(a,z,lo);hi=np.where(a,hi,z)
    x[:,-1]=(x[:,:-1].sum(1)+(lo+hi)/2+PHI/(2*np.pi))%1
    return x
def job(i):
    amp=AMPLITUDES[i];g=Grid(6,2);ang=angles(g)-PHI
    cos=np.cos(ang);sin=np.sin(ang)
    peak=amp*np.sinc(1./g.B)**g.d
    true=(1+peak*cos)/g.M
    rows=[]
    for n in (4096,65536):
        for j in range(32):
            seed=391880207+i*1000000+n+157*j
            X=draw(g,n,amp,seed)
            grad,sh=e.protected_fit(g,X);co=e.mix(grad,sh);de=e.mix(grad,sh,.25)
            res={}
            for key,v in [('input',grad),('output',co),('dephased',de),('population',e.mix(true,sh))]:
                C=2*v@cos;S=2*v@sin
                res[key+'_C']=float(C);res[key+'_S']=float(S)
                res[key+'_H']=float(np.linalg.norm(np.sqrt(v)-np.sqrt(true))/np.sqrt(2))
                res[key+'_off']=float(g.M*(v@v)-1.-.5*(C*C+S*S))
            rows.append(dict(case=str(amp),n=n,seed=seed,res=res))
    return rows
def report(rows):
    print('Weak interactions, phase',PHI,'all losses here use exact grid masses')
    for amp in AMPLITUDES:
        for n in (4096,65536):
            z=[r['res'] for r in rows if r['case']==str(amp) and r['n']==n]
            vals=lambda k:np.mean([r[k] for r in z])
            print('amplitude',amp,'n',n,'grid signal',round(amp*np.sinc(.25)**6,5),'exactly retained in population',sum(r['population_H']<1.e-11 for r in z),'of',len(z),
                  'mean projected population, input, output',np.round([vals(k+'_C') for k in ('population','input','output')],6),
                  'mean H input, output',np.round([vals(k+'_H') for k in ('input','output')],6))
if __name__=='__main__':sc.run(job,range(len(AMPLITUDES)),'weak_test.json',report)
