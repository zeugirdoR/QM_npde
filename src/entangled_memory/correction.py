"""Population calibration of the magnetization using only known hardware settings.
No truth labels or empirical counts of ones enter the transformation.
"""
from pathlib import Path
from math import comb
import json,time
import numpy as np
from scipy.linalg import expm
import bench,truth,report,memory
from roots import Grid

class Calibration:
    def __init__(self,K):
        j=np.arange(K+1);e=.5j*np.sqrt((K-j[:-1])*(j[:-1]+1))
        Jy=np.diag(e,-1)+np.diag(np.conj(e),1)
        D=np.diag(((K-2*j)**2-K)/2/(K-1))
        init=np.sqrt([comb(K,i)/(2**K) for i in j])
        self.n=32;self.m=512;self.map=[];u=np.linspace(0.,1.,65)
        self.slope=1.
        for tau in np.linspace(0.,1.,self.n+1):
            v=np.array([abs(expm(-1j*(tau*D-a*Jy))@init)**2@(1.-2*j/K) for a in u])
            self.slope=min(self.slope,float(np.diff(v).min()*64))
            assert self.slope>.3 and abs(v[0])<1e-12
            self.map.append(np.interp(np.linspace(0,1,self.m+1),v,u))
        self.map=np.stack(self.map)
    def __call__(self,p,v,B):
        w=B>>(np.floor(np.log2(np.arange(1,B))).astype(int)+1)
        tau=v/(v+np.tile(w,len(v)//(B-1)))
        a=tau*self.n;b=np.minimum(abs(2*p-1),1.)*self.m
        i=np.minimum(a.astype(int),self.n-1);j=np.minimum(b.astype(int),self.m-1)
        A=a-i;D=b-j
        delta=sum(((A if k else 1-A)*(D if h else 1-D))*self.map[i+k,j+h] for k in [0,1] for h in [0,1])
        return .5*(1+np.sign(p-.5)*np.minimum(delta,tau))
def run():
    rows=report.read();out=[];cache={}
    for (law,n),z in report.groups(rows):
        g=Grid(z[0]['d'],z[0]['bits']);pts=bench.cells(g)
        if n==4096:W=truth.continuous_weights(law,g)
        K=g.d+2
        if K not in cache:
            start=time.perf_counter();cache[K]=Calibration(K)
            print('calibration',K,'seconds',time.perf_counter()-start,'minimum grid slope',cache[K].slope,flush=True)
        for r in z[::8]:
            seed=r['seed'];X=truth.data(law,g,n,seed)
            test=np.random.default_rng(seed+51).random((1024,g.d))
            d=dict(seed=seed,law=law,N=n,stats=r['stats'].copy())
            for k in ('ideal','shots'):
                t0=time.perf_counter_ns()
                m=memory.fit(X,g.bits,k,bench.SHOTS,seed+35,calibration=cache[K])
                _=m.pdf(test)
                ms=(time.perf_counter_ns()-t0)*1e-6
                d['stats']['cal_'+k]=dict(**truth.assess(m.pdf(pts)/g.M,W),ms=ms)
            out.append(d)
        Path('corrected.json').write_text(json.dumps(out,indent=1));print('done',law,n,flush=True)
    summarize(out)
def summarize(out):
    for k in ['hist','grid','forest','sine','ideal','shots','cal_ideal','cal_shots']:
        print(k,'mean H',report.val(out,k).mean(),'median ms',np.median(report.val(out,k,'ms')))
    for k in ['cal_ideal','cal_shots']:
        for comp in ['hist','grid','ideal']:
            print(k,'vs',comp,report.interval(out,k,comp),'wins',sum(report.val(out,k)<report.val(out,comp)))
if __name__=='__main__':run()
