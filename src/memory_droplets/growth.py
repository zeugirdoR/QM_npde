"""Robustness and actual growth at fixed inputs. Angles are never fitted on new draws."""
import numpy as np,truth,study as sc,population as m,tune,experiment
from roots import Grid
from settings import A,T,AD,TD,INDEPENDENT
from itertools import combinations
def winners(d):
    ix=np.repeat([g==d for n,g,b in truth.CASES],24)
    Y=np.load('dev.npy')[ix].mean(0)
    return {method:min((s,a,t) for s,(k,a,t) in zip(Y,tune.trial) if k==method)[1:] for method in ('coherent','dephased','shrink','independent','shared')}
def pair_tags(f):
    d=f.M
    # Each memory tests whether a pair belongs to a flagged Walsh support.
    z=[]
    for i,j in combinations(range(d),2):
        mask=(1<<i)|(1<<j)
        flag=(f.labels&mask)==mask
        z.append((-np.sum(f.c[flag]**2),i,j,flag))
    z.sort(key=lambda u:u[:3])
    return z
def add_pairs(f,z,M):
    labels=sum((v.astype(int)<<i) for i,(_,_,_,v) in enumerate(z[:M]))
    return m.Memory(f.g,f.p,f.c,labels,M,f.a,f.t)
def job(i):
    name,d,bits=truth.CASES[i];g=Grid(d,bits)
    W=truth.continuous_weights(name,g).mean(0)
    rows=[r for r in sc.read('results.json') if r['case']==name]
    settings=winners(d)
    out=[]
    for rr in rows:
        X=truth.data(name,g,rr['n'],rr['seed'])
        f=m.learn(X,bits);F=f.grouped()
        H=lambda q:float(np.sqrt(max(0,1-W@np.sqrt(q))))
        res={k:rr['res'][k] for k in ('gradient','coherent','dephased','dual','overlap')}
        assert abs(H(f.exact())-res['coherent'])<1e-10
        for k,(a,t) in settings.items():
            if k=='shrink':
                v=F[0]+a*(np.sqrt(f.p)-F[0]);q=v*v/(v@v)
            elif k=='shared':q=m.law(F,m.shared(d,a))
            elif k=='independent':q=m.law(F,m.independent(d,a))
            else:q=m.law(F,m.gram(d,a,t,False,k=='dephased'))
            res[k+'_dim']=H(q)
        if d>=4:
            z=pair_tags(f)
            for M in range(2,7):
                h=add_pairs(f,z,M);F=h.grouped()
                for k,K in [('pair',m.gram(M,A,T)),('match',m.gram(M,A,T,False,True)),
                            ('dep',m.gram(M,AD,TD,False,True)),('prod',m.independent(M,INDEPENDENT))]:
                    res[k+str(M)]=H(m.law(F,K))
                res['active'+str(M)]=float(sum(a<-1e-20 for a,*_ in z[:M]))
            size=min(6,2+int(np.floor(np.log2(rr['n']/4096))))
            for k in ('pair','dep','match','prod'):res[k+'grow']=res[k+str(size)]
        out.append(dict(case=name,n=rr['n'],seed=rr['seed'],res=res))
    return out
def report(rows):
    for d in (2,3,4,6):print('dimension',d,winners(d))
    print('family exclusion: main coherent minus dephased')
    for name,*_ in truth.CASES:
        print(name,sc.interval([r for r in rows if r['case']!=name],'coherent','dephased'))
    def mean(rs,k):return np.mean([r['res'][k] for r in rs])
    print('Dimension-calibrated sensitivity, same 576 rows. Contrast against dimension-specific coherent.')
    for k in rows[0]['res']:
        print(k,mean(rows,k),*experiment.compare(rows,'coherent_dim',k))
    subset=[r for r in rows if 'pair6' in r['res']]
    print('Four families, nrows',len(subset),'coh, matched, tuned, product, gradient, dual; paired vs retuned, prod, gradient, 2; #active')
    for s in ['2','3','4','5','6','grow']:
        k='pair'+s
        print(s,np.round([mean(subset,j) for j in (k,'match'+s,'dep'+s,'prod'+s,'gradient','dual')],9),*[sc.interval(subset,k,j) for j in ('dep'+s,'prod'+s,'gradient','pair2')],mean(subset,'active'+s) if s!='grow' else '')
    for n in truth.SIZES:
        z=[r for r in subset if r['n']==n]
        print(n,'pair6-pair2',*experiment.compare(z,'pair6','pair2'))
if __name__=='__main__':sc.run(job,range(6),'growth.json',report)
