"""Shot budgets, device costs and the high-dimensional classical simulation bound."""
from pathlib import Path
import json
import numpy as np
from math import pi,sqrt,log
import filter,truth,report,circuit,bench
from roots import Grid
from collections import Counter

def resources(g,n,R,T):
    m,b,d=g.m,g.bits,g.d;l=R.bit_length()-1;L=2*m+l+2;G=m+l+2
    # Count every use of the prepared root and its inverse. Reference enters 4R−2 times.
    preps=T*(4*R-1);ccx=0;cx=0;ry=0
    for h in range(m):
        groups=n.reshape(1<<h,2,-1).sum(axis=2)
        u=int((groups[:,1]>0).sum())
        if not h:ry+=u
        else:cx+=2*u;ry+=2*u;ccx+=2*(h-1)*u
    ry*=preps;ccx*=preps;cx*=preps
    cx+=(preps+1)*3*d*(b//2);cu1=(preps+1)*d*b*(b-1)//2
    ccx+=T*(2*(R-1)*4*m+2*(l-1)+2*(l+m-1))+(T-1)*(G-1+L-1)+2*(G-1)+m
    cx+=T*(2*(R-1)*2*m+2)+m
    return dict(qubits=2*L-1+m,preps=preps,ccx=ccx,cx=cx,cu1=cu1,ry=ry)

def checkcosts():
    for d,b,R,j in [(2,1,8,0),(2,1,8,2),(1,2,4,1),(2,3,8,2)]:
        g=Grid(d,b);n=np.zeros(g.M,int);n[[0,3]]=32
        a=resources(g,n,R,3**j);z=Counter(k[0] for k in circuit.construct(g,n,R,j))
        assert all(z[k]==a[k] for k in ('ccx','cx','cu1','ry')),(a,z)
        assert a['qubits']==circuit.specs(g,R)[-1][-1]+1

def bound(s0,R,T):
    C=(R*R-1)/3.
    return min(1.,C*sqrt(s0/2.)) if T is None else min(1.,sqrt(T)*C*s0,C*sqrt(s0/2.))
def bounds():
    rng=np.random.default_rng(98911);tests=0;ratio=0.
    for m in (4,6,8,10,12,14):
        M=1<<m
        for K in (1,2,4,12):
            for _ in range(6):
                n=np.bincount(rng.integers(M,size=K),minlength=M)
                c=filter.spectrum(Grid(m,1),n);s0=abs(c.flat[0])**2
                for R in (2,4,8,16):
                    v=filter.state(c,R)
                    for T in (None,1,9):
                        q=filter.law(v,T);H=np.linalg.norm(np.sqrt(q)-1/sqrt(M))/sqrt(2)
                        B=bound(s0,R,T);assert H<=B+1.e-12
                        ratio=max(ratio,H/B);tests+=1
    print('Uniform fallback bound, checks',tests,'max ratio',ratio)
    d=32;B=4;N=4096;g=Grid(d,2);R=filter.scale(g,N)
    print('32D support<=N, R',R,'M',g.M,'upper bounds H to uniform, ideal and T=9',bound(N/g.M,R,None),bound(N/g.M,R,9))
def run():
    checkcosts();bounds();extras=[]
    for (law,n),group in report.groups(report.read()):
        g=Grid(group[0]['d'],group[0]['bits']);W=truth.continuous_weights(law,g)
        for r in group:
            seed=r['seed'];X=truth.data(law,g,n,seed);counts=g.counts(X)
            R=filter.scale(g,n);c=filter.spectrum(g,counts);v=filter.state(c,R);items={}
            for T in (1,3,9,27):
                q=filter.law(v,T)
                items['T'+str(T)]=truth.assess(q,W)['H']
            q=filter.law(v,9)
            for S in (4096,65536,1048576):
                out=np.random.default_rng(seed+41).multinomial(S,q)/S
                items['S'+str(S)]=truth.assess(out,W)['H']
            assert abs(items['S65536']-r['stats']['shots']['H'])<1e-10
            items['H_uniform']=np.sqrt(1.-np.mean(W.sum(axis=1))/sqrt(g.M))
            inv=resources(g,counts,R,9)
            extras.append(dict(seed=seed,stats=items,ops=inv))
    Path('extra.json').write_text(json.dumps(extras,indent=1))
    for k in extras[0]['stats']:print(k,np.mean([r['stats'][k] for r in extras]))
    for k in extras[0]['ops']:
        a=[r['ops'][k] for r in extras]
        print(k,min(a),np.median(a),max(a))
if __name__=='__main__':run()
