"""Measurement and bandwidth sensitivity and estimates of compiled gate counts."""
import json,math
import numpy as np
from pathlib import Path
import model,truth,report
from sparse.simulator import SparseHeat
from roots import Grid
def inventory(g,ids,t):
    # Count virtual Toffolis and all local controlled-X and two-wire controlled phases separately.
    m,b,d,B=g.m,g.bits,g.d,g.B
    n=len(ids)
    def packet(j,scale):
        rotations=d*(B-1)+int(scale<1)
        # Direct controls by a conjunction, plus QFT and inverse QFT.
        tof=2*(m-1)*n+2*(b-1)*rotations
        cxs=2*sum(int(x).bit_count()+1 for x in ids)+2*rotations+6*(b//2)*d
        cphase=b*(b-1)*d
        copies=2*j+1
        return dict(ccx=copies*tof+j*2*((d-1)+(m+d)),cx=copies*cxs,cu1=copies*cphase,
                    ry=2*copies*(n+rotations),uses=copies*n)
    h=model.filtered(g,model.amplitudes(g,np.bincount(ids,minlength=g.M)),t)[1]
    j,scale=model.exact_schedule(h)
    return dict(qbits=2*(m+d+1)-1,exact=packet(j,scale),fixed=packet(4,1.))
def study():
    allz=[]
    for (law,n),z in report.groups(report.read()):
        g=Grid(z[0]['d'],z[0]['bits']);W=truth.continuous_weights(law,g)
        for x in z:
            seed=x['seed'];ids=g.labels(truth.data(law,g,n,seed))
            b=model.amplitudes(g,np.bincount(ids,minlength=g.M))
            data=model.packet(g,b,x['tau']);stats={}
            for l in (0,1,2,3):
                q=model.fixed(data,l)
                stats['level'+str(l)]=truth.assess(q,W)['H']
            q=model.fixed(data,2)
            for s in (4096,65536,1048576):
                y=np.random.default_rng(seed+41).multinomial(s,q)/s
                stats['s'+str(s)]=truth.assess(y,W)['H']
            assert abs(stats['s65536']-x['stats']['shots']['H'])<1.e-10
            cap=min(x['tau'],np.log(4)/(4*g.d))
            z2=model.packet(g,b,cap)
            assert z2[1]>=.25-1e-12
            stats['capped']=truth.assess(z2[0],W)['H']
            stats['cap9']=truth.assess(model.fixed(z2,2),W)['H']
            allz.append(dict(seed=seed,stats=stats,inventory=inventory(g,ids,x['tau'])))
    Path('extra.json').write_text(json.dumps(allz,separators=(',',':')))
    for k in allz[0]['stats']:print(k,np.mean([r['stats'][k] for r in allz]))
    for mode in ('exact','fixed'):
        for tag in ('ccx','cx','cu1','ry','uses'):
            a=[r['inventory'][mode][tag] for r in allz];print(mode,tag,min(a),np.median(a),max(a))
def sparse_check():
    rng=np.random.default_rng(256136);B=4;d=32;N=4096;S=64
    support=rng.integers(B,size=(S,d));rows=support[rng.integers(S,size=N)]
    def prob(alg,x):
        return (alg.root@np.prod(alg.A[x,alg.z],axis=1))**2/alg.p
    def cost(t):
        a=SparseHeat(rows[:3072],B,t,2)
        word,freq=np.unique(rows[3072:],axis=0,return_counts=True)
        return float(-sum(w*np.log(.999*prob(a,x)+.001/B**d) for x,w in zip(word,freq)))
    cap=np.log(4)/(4*d);tau=.3149802624737183
    options=[0.,.001,.003,.006,cap,.025,.05,.1,tau];pick=min(options,key=cost)
    result=[]
    for t in options:
        alg=SparseHeat(rows,B,t,2)
        mass=np.array([prob(alg,x) for x in support]);finite=np.array([alg.prefix(x) for x in support])
        H=lambda q:float(np.sqrt(max(0,1.-np.sqrt(q/S).sum())))
        row=dict(t=t,p=alg.p,iterations=model.exact_schedule(alg.p)[0],H=H(mass),H9=H(finite),heldout=cost(t),selected=bool(t==pick))
        result.append(row)
        print('sparse',row)
    Path('adapt.json').write_text(json.dumps(result,indent=1))
if __name__=='__main__':study();sparse_check()
