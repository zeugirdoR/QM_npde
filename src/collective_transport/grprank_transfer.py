"""Single-row transfer by small determinants, plus independent full-state checks."""
import math, numpy as np
from functools import lru_cache
def single_particle(g,a):
    G=np.eye(g);c,s=math.cos(a/2),math.sin(a/2)
    for i in [*range(g-1),*reversed(range(g-1))]:
        x,y=G[i].copy(),G[i+1].copy()
        G[i]=c*x+s*y
        G[i+1]=c*y-s*x
    return G
def order(m,b):
    return [b*(k%(m//b))+k//(m//b) for k in range(m)]
@lru_cache(maxsize=8)
def geometry(g,phi):
    n=1+g*g
    eye=np.eye(g,dtype=np.int8)
    d=np.vstack([np.zeros(g,np.int8),(eye[:,None]-eye[None,:]).reshape(-1,g)])
    ss,lookup=np.unique((d[:,None]+d[None,:]).reshape(-1,g),axis=0,return_inverse=True)
    # Four possible spectator sites. Zeros are padded with vanishing coefficients.
    ids=np.zeros((len(ss),4),int)
    for i,w in enumerate(ss):
        nonzero=np.flatnonzero(w)
        ids[i,:len(nonzero)]=nonzero
    phase=np.exp(-1j*phi*ss)
    eta=np.zeros(ids.shape,complex)
    for i in range(4):
        active=(ss!=0).sum(1)>i
        eta[active,i]=phase[active,ids[active,i]]-1.
    return phase,ids,eta,lookup.reshape(n,n),np.exp(-1j*phi*(d@d.T))
def factors(C,geom):
    phase,ids,eta,lookup,edge=geom
    L=np.eye(4)+eta[:,:,None]*C[ids[:,:,None],ids[:,None,:]]
    Z=np.linalg.det(L)
    adj=np.empty_like(L)
    for i in range(4):
        for j in range(4):
            adj[:,j,i]=(-1)**(i+j)*np.linalg.det(np.delete(np.delete(L,i,axis=1),j,axis=2))
    R=C[ids]
    # For each neighbor sum, calculate all rank-one insertions at once.
    B=Z[:,None,None]*C-((R.transpose(0,2,1)@adj)*eta[:,None,:])@R
    B=B.transpose(0,2,1)*phase[:,None,:]
    arr=np.column_stack((Z,B.reshape(len(Z),-1)))
    T=arr[lookup].transpose(0,2,1)*edge[None,:,:]
    return T
class RowTransfer:
    """Column order is least-significant bits first, cycling over coordinates.
    This demonstration caches a full g^6 table per distinct column.
    """
    def __init__(self,rows,m,b=1,a=.65,u=0.,phi=math.pi):
        g=len(rows);self.js=order(m,b);self.g=g;self.m=m
        assert m>=1 and b>0 and not m%b and g>=2 and all(0<=q<1<<m for q in rows)
        geom=geometry(g,phi);self.T=[];self.coef=[];self.gates=[];self.n=1+g*g
        cache={}
        for k,j in enumerate(self.js):
            x=tuple((int(z)>>j)&1 for z in rows)
            ang=a*2.**(-u*(k//(m//b)))
            key=(x,ang)
            if key not in cache:
                G=single_particle(g,ang)
                C=(G*np.array(x))@G.T
                T=factors(C,geom)
                ones=np.zeros((g,self.n))
                ones[:,1:]=(G.T[:,:,None]*G.T[:,None,:]).reshape(g,-1)
                cache[key]=T,ones
            T,ones=cache[key]
            self.T.append(T);self.coef.append(ones)
        self.ident=np.zeros(self.n)
        self.ident[0]=1.
    def weight(self,r,k,bit):
        if bit is None:return self.ident
        return self.coef[k][r] if bit else self.ident-self.coef[k][r]
    def start(self):
        a=np.zeros((self.n,self.n),complex);a[0]=1.
        return a
    def step(self,k,A):
        return np.einsum('le,ler->er',A,self.T[k],optimize=False)
    def prob(self,r,out,mask=None):
        """Full per-row label query or partial event on set bits of mask."""
        if mask is None:mask=(1<<self.m)-1
        assert 0<=r<self.g and 0<=mask<1<<self.m
        A=self.start()
        for k,j in enumerate(self.js):
            B=self.step(k,A)
            A=B*self.weight(r,k,(out>>j)&1 if (mask>>j)&1 else None)[:,None]
        return self.real(A[:,0].sum())
    def pooled(self,out,mask=None):
        return sum(self.prob(r,out,mask) for r in range(self.g))/self.g
    @staticmethod
    def real(v):
        if abs(v.imag)>2.e-9 or v.real< -2.e-9 or v.real>1+2.e-9:
            raise ArithmeticError('Unstable contraction')
        return min(1.,max(0.,float(v.real)))
    def sample(self,rng,row=None,force=None):
        """Sample one requested output row, or a uniform output row by default.
        If force is an integer label, return its probability and the prefix probabilities.
        """
        r=int(rng.integers(self.g)) if row is None else row
        A=self.start();z=0;series=[];mass=1.
        for k,j in enumerate(self.js):
            B=self.step(k,A)
            # If all later sites are unobserved, only the next column matters.
            tail=self.T[k+1][:,0,0] if k+1<self.m else 1.
            w1=self.weight(r,k,1)
            p=self.real((w1*B[:,0]*tail).sum())
            bit=int(rng.random()<p) if force is None else force>>j&1
            val=p if bit else 1.-p
            mass*=val;series.append(mass)
            z|=bit<<j
            if force is not None and mass<1e-13:
                series.extend([0.]*(self.m-k-1))
                return mass,series
            A=B*self.weight(r,k,bit)[:,None]/val
        return z if force is None else (mass,series)
def check():
    from group_gate.verify import logical
    rng=np.random.default_rng(5839103)
    maxes=np.zeros(4);num=0;tests=0;prefcount=0
    for g,m,b in [(2,4,2),(3,4,2),(3,5,1),(4,3,1),(5,3,1),(6,2,1)]:
        for i,(a,u,phi) in enumerate([(.36,0.,math.pi),(1.3,1.,math.pi/2),(2.1,.3,-.812),(math.pi/2,0.,math.pi)]):
            rows=list(map(int,rng.integers(1<<m,size=g)))
            if i==3:rows=[(1<<m)-1 if r%2 else 0 for r in range(g)]
            t=RowTransfer(rows,m,b,a,u,phi)
            pr,state=logical(rows,b,m,a,u,phi)[:2];p=abs(np.array(state))**2
            idx=np.arange(len(p));vals=np.arange(1<<m)
            out=[]
            for r in range(g):
                ref=np.bincount((idx>>(m*r))%(1<<m),weights=p,minlength=1<<m)
                q=np.array([t.prob(r,z) for z in vals])
                maxes[0]=max(maxes[0],max(abs(q-ref)));out.append(q)
                for z in vals:
                    mass,steps=t.sample(rng,r,z);num+=1
                    maxes[1]=max(maxes[1],abs(mass-ref[z]))
                    mask=0
                    for j,v in zip(t.js,steps):
                        mask|=1<<j
                        maxes[2]=max(maxes[2],abs(v-ref[vals&mask==z&mask].sum()));prefcount+=1
                for _ in range(4):
                    mask,z=rng.integers(1<<m,size=2)
                    v=t.prob(r,z,mask)
                    maxes[3]=max(maxes[3],abs(v-ref[vals&mask==z&mask].sum()))
            assert max(abs(np.mean(out,0)-pr))<1.e-10
            tests+=1
    print('Transfer tests, labels, prefixes, maximum errors (query, sequential, prefix, masked)',tests,num,prefcount,maxes)
    assert max(maxes)<1.e-10
    return dict(tests=tests,labels=num,prefixes=prefcount,maximum=maxes.tolist())
if __name__=='__main__':check()
