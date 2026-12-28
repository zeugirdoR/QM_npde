"""Physical group commutators, projected fourth-order controls and exact dephased evaluation."""
from dataclasses import dataclass
from functools import lru_cache
import numpy as np
import rewrite as r, turns as tr, model, rewrite_gate,study as sc
from roots import Grid
from itertools import product
def inverse(seq):return [(*s[:-1],-s[-1]) for s in reversed(seq)]
def loop(p,q,t):
    x=(*p[:3],'X',t);z=(*q[:3],'Z',t)
    return [x,z,(*x[:-1],-t),(*z[:-1],-t)]
def pulses(pair,t,kind='strict',orient=1):
    p,q,sigma=pair
    if kind=='short':
        ops=loop(p,q,t)
        return ops if orient==1 else inverse(ops)
    a=loop(p,p,t);b=loop(q,q,-t)
    if orient*sigma<0:a=inverse(a)
    return a+b+inverse(a)+inverse(b)
@lru_cache(None)
def memory(t):
    # Local word 2*b_j+b_i. Local Pauli actions are column maps.
    u=np.eye(4)
    for axis,ang in [('X',t),('Z',t),('X',-t),('Z',-t)]:
        f,s=r.action(2,0,axis)
        v=np.empty_like(u);v[f]=s[:,None]*u
        u=np.cos(ang)*u+np.sin(ang)*v
    return u
def strict_state(f,t,orient=1):
    g=f.g
    used=sorted({v for p,q,s in f.pairs for v in (p[2],(p[2]+1)%g.d)})
    x=np.zeros((1<<len(used),g.M));x[0]=f.s
    for p,q,s in f.pairs:
        if not np.any(p[1]) or not np.any(q[1]):continue
        A=memory(t) if s*orient==1 else memory(t).T;B=memory(-t)
        i=used.index(p[2]);j=used.index((p[2]+1)%g.d)
        ids=np.arange(len(x));z=ids[(ids&((1<<i)|(1<<j)))==0]
        block=np.array([z,z^(1<<i),z^(1<<j),z^(1<<i)^(1<<j)])
        for step,M in [(p,A),(q,B),(p,A.T),(q,B.T)]:
            y=r.proj(g,x,step);v=(M-np.eye(4))@y[block].reshape(4,-1)
            x[block]+=v.reshape(4,-1,g.M)
    return x
def normlaw(y):return y*y/(y@y)
def short4(f):
    z=np.zeros_like(f.s);s=f.s
    for p,q,sign in f.pairs:
        P=lambda x:r.proj(f.g,x,p);Q=lambda x:r.proj(f.g,x,q)
        u=P(s);v=Q(s);pq=P(v);qp=Q(u);pqp=P(qp);qpq=Q(pq)
        T=.25*(pq-qp)-.5*(pqp+qpq)-Q(pqp)
        z+=(qp+pq)**2+2*s*T
    return z
def normalize_positive(x):
    z=np.maximum(0.,x);return z/z.sum()
def phi(t):return .5*(1.-np.cos(t)**4)
def reflection_table(f):
    # Reduce the 16 choices of two alternating involutions on each edge to eight words.
    # Conditional on k active reflections, the probabilities are Bernstein polynomials.
    g=f.g;H=4*len(f.pairs)
    Y=np.zeros((H+1,g.M))
    V=f.s[None,:];weights=np.zeros((1,H+1));weights[0,0]=1.
    for p,q,s in f.pairs:
        P=lambda v:v-2*r.proj(g,v,p)
        Q=lambda v:v-2*r.proj(g,v,q)
        a=P(V);b=Q(V);ab=Q(a);ba=P(b);aba=P(ab);bab=Q(ba);abab=Q(aba)
        V=np.concatenate([V,a,b,ab,ba,aba,bab,abab])
        def shift(n):
            x=np.roll(weights,n,axis=1);x[:,:n]=0;return x
        w1=shift(1);w2=shift(2);w3=shift(3);w4=shift(4)
        weights=np.concatenate([weights+2*w2,2*w1+w3,2*w1+w3,3*w2,w2,w3,w3,w4])
    Y=weights.T@(V*V)
    return Y
def deph_law(Y,p):
    k=np.arange(len(Y));q=(p**k*(1-p)**(len(Y)-1-k))@Y
    assert np.min(q)>-1e-14 and abs(q.sum()-1)<1e-10
    return q
@dataclass
class Fit:
    g:Grid
    s:np.ndarray
    pairs:list
    tangent:np.ndarray
    def spec(self,t,kind='strict',orient=1):
        return [step for pair in self.pairs for step in pulses(pair,t,kind,orient)]
    def law(self,t,kind='strict',orient=1):
        if kind=='strict':
            x=strict_state(self,t,orient);q=np.einsum('ij,ij->j',x,x)
            assert abs(q.sum()-1.)<1e-10
            return q
        if kind=='short':return r.law(self.g,self.s,self.spec(t,kind,orient))
        raise ValueError('Use strict or short')
    def dephased(self,t,kind='strict'):
        return deph_law(reflection_table(self),phi(t) if kind=='strict' else np.sin(t/2)**2)
    def proxy(self,eta):return normlaw(self.s+eta*self.tangent)
    def qasm(self,t,kind='strict',orient=1,dephase=False):
        return rewrite_gate.compile_circuit(self.g,self.s**2,self.spec(t,kind,orient),dephase)[0]
    def query(self,Q,masses):return model.query(self.g,masses,np.asarray(Q,float))
    def from_counts(self,counts):
        out=np.zeros(self.g.M)
        for key,value in counts.items():
            idx=int(key.replace(' ',''),2) if isinstance(key,str) else int(key)
            if idx<0 or idx>=len(out) or value<0 or int(value)!=value:raise ValueError('Bad counts')
            out[idx]+=value
        if not out.sum():raise ValueError('Empty histogram')
        return out/out.sum()
def from_source(g,src,limit=3):
    plan=r.fit_source(g,src);steps=plan.specs(1.,1.)
    target=src[1]/np.linalg.norm(src[1]);x=plan.s;edges=[]
    for i in range(g.d):
        p,q=steps[2*i:2*i+2]
        a=r.proj(g,x,p);b=r.proj(g,x,q)
        comm=r.proj(g,b,p)-r.proj(g,a,q)
        # Rank by total root power in both flagged sets. Orient the commutator toward the omitted-fold mean.
        score=float(a@a+b@b)
        sign=1 if (target-x)@comm>=0 else -1
        edges.append((-score,i,(p,q,sign),sign*comm))
    chosen=sorted(sorted(edges,key=lambda z:z[:2])[:limit],key=lambda z:z[1])
    return Fit(g,x,[e[2] for e in chosen],sum(e[3] for e in chosen))
def learn(X,bits,limit=3):
    X=np.asarray(X,float)
    if X.ndim!=2 or len(X)<16 or X.shape[1]<2 or int(bits)!=bits or bits<1 or limit<1 or int(limit)!=limit:
        raise ValueError('Supply unit cube observations with d>=2, n>=16 and positive integral bits and edge limit.')
    g=Grid(X.shape[1],int(bits))
    return from_source(g,tr.source(g,X),int(limit))
