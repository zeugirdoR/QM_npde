"""Classical polynomial proxy through order three, and sign controls."""
from itertools import combinations
import numpy as np,rewrite as r,study as sc,truth,turns as tr, sys
from functools import lru_cache
from experiment import comp,average,H,angles
@lru_cache(None)
def cycles(d):
    bits=[]
    for i in range(d):bits.extend([(1<<i)^(1<<((i+1)%d)),1<<i])
    bybit={}
    for j,h in enumerate(bits):bybit.setdefault(h,[]).append(j)
    pairs=[];triples=[]
    for j,h in enumerate(bits):
        pairs += [(i,j) for i in bybit[h] if i<j]
    for i in range(d):
        spec=[2*i,2*i+1,2*((i+1)%d)+1]
        triples.append(tuple(sorted(spec)))
    if d==3:triples.append((0,2,4))
    return pairs,triples
def series(f,a,b):
    # Compute the diagonal probability expansion, excluding degree >=4.
    d=f.g.d;s=f.s;spec=f.specs(a,b)
    def apply(i,z):return spec[i][4]*r.proj(f.g,z,spec[i])
    def sign(i,word):
        j=i//2
        return (1.-2*((word>>j)&1))*(1.-2*((word>>((j+1)%d))&1) if i%2 else 1.)
    def bit(i):
        j=i//2;return (1<<j) ^ (0 if i%2 else 1<<((j+1)%d))
    single=[apply(j,s) for j in range(2*d)]
    q2=s*s+sum(x*(x-spec[i][4]*s) for i,x in enumerate(single))
    pairs,triples=cycles(d)
    for i,j in pairs:
        q2+=2*(single[i]*single[j]+sign(j,bit(i))*s*apply(j,single[i]))
    delta=np.zeros_like(s)
    for i,j,k in triples:
        ij=sign(j,bit(i))*apply(j,single[i])
        ijk=sign(k,bit(i)^bit(j))*apply(k,ij)
        ik=sign(k,bit(i))*apply(k,single[i])
        jk=sign(k,bit(j))*apply(k,single[j])
        delta+=2*(s*ijk+ij*single[k]+ik*single[j]+jk*single[i])
    assert abs(q2.sum()-1)<1e-10 and abs(delta.sum())<1e-10
    return q2,delta
def positive(x):
    a=np.maximum(0.,x);return a/a.sum()
def approx(f,a,b):
    q2,z=series(f,a,b);return positive(q2+z)
def job(task):
    i,offset=task;name,d,b=truth.CASES[i];g=r.Grid(d,b)
    rows=[z for z in sc.read('results.json') if z['case']==name][offset::3]
    a,c=angles('coherent',d,sc.read('choice.json'))
    w=np.load('weights_'+name+'.npy').mean(0);out=[]
    for rec in rows:
        X=truth.data(name,g,rec['n'],rec['seed']);f=r.learn(X,b)
        q=f.exact(a,c);flipped=f.exact(-a,c)
        q2,z=series(f,a,c);q3=positive(q2+z)
        score=lambda p:float(np.sqrt(max(0,1-np.sqrt(p)@w)))
        row={k:rec['res'][k] for k in ('coherent','dephased','dual','matched')}
        assert abs(row['coherent']-score(q))<1e-10
        row.update(flip=score(flipped),even=score(.5*(q+flipped)),quadratic=score(positive(q2)),cubic=score(q3),
                   sign_tv=float(.5*np.sum(abs(q-flipped))),discrepancy=H(q3,q),clip=float(-np.sum(np.minimum(q2+z,0.))),
                   odd_resid=float(np.linalg.norm(.5*(q-flipped)-z)),odd=float(np.linalg.norm(.5*(q-flipped))))
        out.append(dict(case=name,n=rec['n'],seed=rec['seed'],res=row))
    return out
def report(rows):
    for k in ('flip','even','quadratic','cubic','dephased','dual'):
        print(k,average(rows,k),*comp(rows,'coherent',k))
    for k in ('sign_tv','discrepancy','clip','odd','odd_resid'):
        x=np.array([r['res'][k] for r in rows]);print(k,'mean median max count >1e-10',np.mean(x),np.median(x),np.max(x),sum(x>1e-10))
    for n,*_ in truth.CASES:
        u=[x for x in rows if x['case']==n]
        print(n,'vs flip and cubic',sc.interval(u,'coherent','flip'),sc.interval(u,'coherent','cubic'))
if __name__=='__main__':
    sc.run(job,[(i,off) for i in range(6) for off in range(3)],'cubic.json',report)
