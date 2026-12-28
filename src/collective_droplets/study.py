"""Paired exact-score study on old and fresh inputs. Truth is used only in evaluation."""
import numpy as np
import json,os,sys
from pathlib import Path
from math import sqrt,pi
from concurrent.futures import ProcessPoolExecutor
from scipy.stats import qmc
from scipy.special import betaln
from scipy.stats import t as student
from roots import Grid
import baselines, challenger, collective, gain, engines, tasks
CASES=tasks.SUITE+[('blocks',3,4),('bend',4,3)]
SIZES=(4096,65536)
LABELS=['collective','raw','half','laplacian','sequential','gaussian','walsh','direct']
BLOCKS=np.random.default_rng(751730).gamma(.55,size=64)
BLOCKS/=BLOCKS.sum()

def params(first,prev):
    mu=.5+.31*np.sin(3*pi*prev-.4)
    sharp=8+15*first
    return mu*sharp,(1-mu)*sharp

def data(law,g,N,seed):
    rng=np.random.default_rng(seed)
    if law=='blocks':
        z=rng.choice(64,N,p=BLOCKS)
        block=(z[:,None]>>(np.arange(3)*2))&3
        return (block+rng.random((N,3)))/4
    if law=='bend':
        X=np.empty((N,4));X[:,0]=rng.random(N)
        for j in range(1,4):X[:,j]=rng.beta(*params(X[:,0],X[:,j-1]))
        return X
    return tasks.draw(law,g,N,rng)

def continuous_weights(law,g):
    if law=='blocks':
        z=np.arange(g.M)
        parent=sum((((z>>(4*j))&15)//4)<<(2*j) for j in range(3))
        return np.tile(np.sqrt(BLOCKS[parent]/64.),(8,1))
    if law=='joint':
        # Exact up to negligible Fourier tail. Test convergence at a second resolution.
        def integrate(K):
            k=np.arange(1,1+K)
            a=np.fft.rfft(np.sqrt(1+.85*np.cos(2*pi*np.arange(2048)/2048))).real/2048
            cells=np.arange(g.M)[:,None]
            centers=(((cells>>(np.arange(g.d)*g.bits))&(g.B-1))+.5)/g.B
            z=centers[:,-1]-centers[:,:-1].sum(1)
            return (a[0]+2*np.cos(2*pi*z[:,None]*k)@(a[k]*np.sinc(k/g.B)**g.d))/sqrt(g.M)
        a=integrate(64)
        assert np.max(abs(a-integrate(128)))<1.e-13
        return np.tile(a,(8,1))
    if law!='bend':return tasks.quadrature(law,g,8,19)
    ans=[]
    for i in range(8):
        X=qmc.Sobol(4,scramble=True,seed=17842+i).random_base2(19)
        logp=np.zeros(len(X))
        for j in range(1,4):
            a,b=params(X[:,0],X[:,j-1])
            logp+=(a-1)*np.log(X[:,j])+(b-1)*np.log1p(-X[:,j])-betaln(a,b)
        ans.append(np.bincount(g.labels(X),weights=np.exp(.5*logp),minlength=g.M)*sqrt(g.M)/len(X))
    return np.stack(ans)

def assess(p,weights):
    assert np.isfinite(p).all() and p.min()>=0 and abs(p.sum()-1)<2.e-10
    a=weights@np.sqrt(p)
    H=np.sqrt(max(0.,1.-a.mean()))
    return dict(H=float(H),quad_se=float(a.std(ddof=1)/(2*sqrt(len(a))*H)))

def one(job):
    law,d,b,N,seed,cohort,weights=job
    g=Grid(d,b);X=data(law,g,N,seed)
    out={}
    for key,(psi,info) in collective.fit_all(g,X).items():
        out[key]=dict(**assess(psi**2,weights),**info)
    e=engines.Engine('exact',np.random.default_rng(seed+3),0)
    old=gain.train(g,X,e)
    out['sequential']=assess(engines.state(g.m,old)**2,weights)
    for k in ['gaussian','walsh']:
        out[k]=assess(getattr(baselines,k)(g,X),weights)
    p,rule=challenger.fit(g,X,True)
    out['direct']=dict(**assess(p,weights),rule=rule)
    return dict(law=law,d=d,bits=b,N=N,seed=seed,cohort=cohort,scores=out)

def summary(rows):
    print('Positive difference favors collective. Limits are nominal paired t intervals, stratified over settings for pools.')
    for cohort in ('main','extra','prior'):
        relevant=[r for r in rows if r['cohort']==cohort]
        if not relevant:continue
        print('\n',cohort,'datasets',len(relevant))
        def values(group,k):return np.array([r['scores'][k]['H'] for r in group])
        groups=[]
        for law,d,b in CASES:
            for N in SIZES:
                group=[r for r in relevant if r['law']==law and r['N']==N]
                if not group:continue
                groups.append(group)
                print(law,N,len(group),'means',*(k+' %.7f'%values(group,k).mean() for k in LABELS))
                for k in ['sequential','gaussian','walsh','direct']:
                    delta=values(group,k)-values(group,'collective')
                    err=student.ppf(.975,len(group)-1)*delta.std(ddof=1)/sqrt(len(group))
                    print('  ',k,'minus collective %+.7f [%+.7f,%+.7f], wins %d/%d'%(delta.mean(),delta.mean()-err,delta.mean()+err,sum(delta>0),len(group)))
        print('Pooled',cohort,'means',*(k+' %.7f'%values(relevant,k).mean() for k in LABELS))
        for k in LABELS[1:]:
            delta=[values(g,k)-values(g,'collective') for g in groups]
            v=np.array([z.var(ddof=1)/len(z) for z in delta])
            df=v.sum()**2/sum(u*u/(len(z)-1) for z,u in zip(delta,v))
            err=student.ppf(.975,df)*sqrt(v.sum())/len(groups)
            mu=np.mean([z.mean() for z in delta])
            print('Pooled',k,'minus collective %+.7f [%+.7f,%+.7f], wins %d/%d'%(mu,mu-err,mu+err,sum(np.concatenate(delta)>0),len(relevant)))
        print('Wins over both Walsh and Gaussian',sum(values(relevant,'collective')<np.minimum(values(relevant,'walsh'),values(relevant,'gaussian'))))
        print('Max KKT',max(r['scores']['collective']['kkt'] for r in relevant),'max integration SE',max(r['scores'][k]['quad_se'] for k in LABELS for r in relevant))

def run():
    rows=[]
    with ProcessPoolExecutor(max_workers=int(os.environ.get('JOBS',4))) as executor:
        for j,(law,d,b) in enumerate(CASES):
            g=Grid(d,b);weights=continuous_weights(law,g)
            print('Running',law,'best possible positive grid H',sqrt(max(0.,1-np.linalg.norm(weights.mean(0)))),flush=True)
            jobs=[]
            for n in SIZES:
                for rep in range(32):
                    seed=40000000+j*1000000+n+100*rep
                    jobs.append((law,d,b,n,seed,'main' if j<4 else 'extra',weights))
                if j<4:
                    for rep in range(16):
                        seed=9700000+j*1000000+n+99*rep
                        jobs.append((law,d,b,n,seed,'prior',weights))
            rows.extend(executor.map(one,jobs,chunksize=2))
            print('Fitted',len(rows),flush=True)
            Path('trials.json').write_text(json.dumps(rows,indent=1))
    summary(rows)
if __name__=='__main__':
    if '--summary' in sys.argv:summary(json.loads(Path('trials.json').read_text()))
    else:run()
