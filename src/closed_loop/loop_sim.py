"""Exact marginal transfer, backwards cones and state ranks for closed-loop Droplets."""
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[key]='1'
from math import pi,sin,cos,exp,prod
from pathlib import Path
import numpy as np,json,sys

def graph(rows,b,d,a,u):
    n=len(rows);h=n//2;B=(1<<b)-1
    if n!=2*h or h<1 or d<2 or b<1:raise ValueError('Invalid layout')
    val=[[int(x)>>(k*b)&B for k in range(d)] for x in rows]
    wire=[[None]*d for r in rows];angle=np.zeros(h*d)
    for k in range(d):
        for i in range(h):
            r=h+(i+k)%h;j=k*h+i
            x,y=val[i][k],val[r][k]
            angle[j]=a*exp(-u*((x-y)/B)**2) if x!=y else 0.
            wire[i][k]=(j,int(x<y),x,y)
            wire[r][k]=(j,int(y<x),y,x)
    edges=[]
    for w in wire:
        for k in range(d if d>=3 else 1):
            A,C=w[k],w[(k+1)%d]
            if A[2]!=A[3] and C[2]!=C[3]:edges.append((A[0],A[1],C[0],C[1]))
    return wire,angle,edges

def event(w,b,label,coords):
    keys=range(len(w)) if coords is None else coords
    result={}
    for k in keys:
        k=int(k);j,_,x,y=w[k]
        z=(int(label)>>(b*k))&((1<<b)-1)
        if z not in (x,y):return None
        if x!=y:result[j]=int(y==z)
    return result

def R(t):return np.array([[cos(t),-sin(t)],[sin(t),cos(t)]])

class OneRound:
    """Compute an arbitrary event on all switches incident to one output row."""
    def __init__(self,G,r,phi):
        wire,t,edges=G;d=len(wire[r]);h=len(wire)//2
        self.d=d;self.w=wire[r];self.t=t
        targets={x[0] for x in self.w}
        f=np.ones((d,4,4,4),complex)
        # x=2*ket+bra is the four-valued target variable per column.
        z=np.arange(4);y=z//2;v=z%2
        external={}
        for i,p,j,q in edges:
            if i in targets and j in targets:
                k=i//h
                e=np.outer((y==p)*1,(y==q)*1)-np.outer((v==p)*1,(v==q)*1)
                f[k]*=np.exp(1j*phi*e)[None,:,:]
            elif (i in targets) != (j in targets):
                if j in targets:i,p,j,q=j,q,i,p
                E=external.setdefault(j,np.zeros((2,4,4),int));k=j//h
                dv=(y==p)*1-(v==p)*1
                if (k-1)%d==i//h:E[q]+=dv[:,None]
                else:
                    assert (k+1)%d==i//h
                    E[q]+=dv[None,:]
        for j,E in external.items():
            # All exterior-exterior phases cancel. Only one classical bit remains per exterior site.
            z=cos(t[j])**2*np.exp(1j*phi*E[0])+sin(t[j])**2*np.exp(1j*phi*E[1])
            f[j//h]*=z[:,None,:]
        self.f=f;self.local={}
        for j,_,_,_ in self.w:
            a=R(t[j])[:,0];V=R(-t[j])
            for m in [0,1,None]:
                M=np.eye(2) if m is None else np.outer(V[m],V[m])
                self.local[j,m]=(np.outer(a,a)*M).ravel()
    def advance(self,M,k,choice):
        j=self.w[k][0]
        T=self.f[k]*self.local[j,choice][None,:,None]
        return np.einsum('pij,ijk->pjk',M.reshape(16,4,4),T).reshape(16,16)
    def draw(self,rng):
        """Sample one output row of switches by positive conditional masses. Does not sample siblings."""
        if not hasattr(self,'right'):
            eye=np.eye(16,dtype=complex)
            self.right=[eye]*(self.d+1)
            for k in range(self.d-1,-1,-1):
                self.right[k]=self.advance(eye,k,None)@self.right[k+1]
        M=self.right[-1];mask=0
        for k in range(self.d):
            Q=[self.advance(M,k,j) for j in (0,1)]
            m=np.array([np.einsum('ij,ji->',q,self.right[k+1]).real for q in Q])
            assert m.min()>-1.e-9 and m.sum()>0
            m=np.maximum(m,0)
            j=int(rng.random()*m.sum()>=m[0])
            M=Q[j]/m[j];mask|=j<<k
        return mask
    def prob(self,query):
        if query is None:return 0.
        F=np.eye(16,dtype=complex)
        for k,(j,_,_,_) in enumerate(self.w):
            F=self.advance(F,k,query.get(j))
        ans=np.trace(F)
        assert abs(ans.imag)<1e-10
        return float(np.clip(ans.real,0.,1.))

def reduced(G,query,phi,L,diagnostic=False,cap=20):
    """Marginal of a coherent L-round circuit using path variables within a backwards cone.
    The dense reference implementation caps any temporary at 2**cap complex numbers.
    """
    if query is None:return 0.
    wire,t,edges=G
    S=set(query);factors=[];bits={};vars_={};seen=0;peak=0
    if not S:return 1.
    def var(l,j):return l*len(t)+j
    sizes=[]
    for l in range(L,0,-1):
        acts=[z for z in edges if z[0] in S or z[2] in S]
        prev=S|{i for i,p,j,q in acts}|{j for i,p,j,q in acts}
        sizes.append([len(S),len(prev)])
        for j in sorted(prev):
            i=var(l,j);bits[i]=2 if j in S else 1
            vars_[i]=(np.arange(4)//2,np.arange(4)%2) if j in S else (np.arange(2),np.arange(2))
            ket,bra=vars_[i];sgn=(-1)**(l-1)
            if l==L and j in S:
                A=R(-sgn*t[j])[query[j]]
                factors.append(((i,),A[ket]*A[bra]))
            if l==1:
                A=R(t[j])[:,0];factors.append(((i,),A[ket]*A[bra]))
            if l<L and j in S:
                nxt=var(l+1,j);K,B=vars_[nxt];A=R(-2*sgn*t[j])
                factors.append(((i,nxt),A[K[None,:],ket[:,None]]*A[B[None,:],bra[:,None]]))
        for i,p,j,q in acts:
            v,w=var(l,i),var(l,j);k,b=vars_[v];K,B=vars_[w]
            z=np.outer((k==p)*1,(K==q)*1)-np.outer((b==p)*1,(B==q)*1)
            factors.append(((v,w),np.exp(1j*phi*z)))
        S=prev
    # Eliminate a variable from a small local union of incident factors.
    while bits:
        neighbors={i:{i} for i in bits}
        for keys,F in factors:
            for i in keys:neighbors[i].update(keys)
        best=min((sum(bits[j] for j in keys),i) for i,keys in neighbors.items())
        cost,i=best;peak=max(peak,cost)
        if cost>cap:raise MemoryError('Marginal exceeded reference contraction cap')
        scope=sorted(neighbors[i]);G=np.ones([1<<bits[j] for j in scope],complex)
        next_=[]
        for keys,F in factors:
            if i not in keys:next_.append((keys,F));continue
            axes=tuple(sorted(range(len(keys)),key=lambda k:keys[k]))
            G*=F.transpose(axes).reshape([1<<bits[j] if j in keys else 1 for j in scope])
        axis=scope.index(i);scope.remove(i)
        next_.append((tuple(scope),G.sum(axis)));factors=next_;del bits[i]
    ans=prod(F.item() for keys,F in factors)
    assert abs(ans.imag)<1.e-10 and -1.e-10<=ans.real<=1+1.e-10
    val=float(np.clip(ans.real,0.,1.))
    return (val,dict(cone=sizes,peak_bits=peak)) if diagnostic else val

def _row(G,b,r,label,phi,L,coords):
    obs=event(G[0][r],b,label,coords)
    if obs is None:return 0.
    if not obs:return 1.
    if L==1:return OneRound(G,r,phi).prob(obs)
    return reduced(G,obs,phi,L)

def row_mass(rows,b,d,r,label,a=.55,u=1.,phi=pi/2,L=1,coords=None):
    """Probability that output row r matches the packed label on the selected coordinates."""
    if L<1 or not (0<=r<len(rows) and 0<=int(label)<1<<(b*d)):raise ValueError('Invalid event')
    return _row(graph(rows,b,d,a,u),b,r,label,phi,L,coords)

def pooled_mass(rows,b,d,label,a=.55,u=1.,phi=pi/2,L=1,coords=None):
    """Expected fraction of terminal rows matching a packed label, optionally on fewer coordinates."""
    if L<1 or not 0<=int(label)<1<<(b*d):raise ValueError('Invalid event')
    G=graph(rows,b,d,a,u)
    if L==1:
        # Only edges incident to a row's target sites survive in its contraction.
        wires,t,edges=G;owners=[[] for _ in t];buckets=[[] for _ in wires]
        for r,w in enumerate(wires):
            for j,*_ in w:owners[j].append(r)
        for e in edges:
            for r in set(owners[e[0]]+owners[e[2]]):buckets[r].append(e)
        return sum(_row((wires,t,z),b,r,label,phi,1,coords) for r,z in enumerate(buckets))/len(rows)
    return sum(_row(G,b,r,label,phi,L,coords) for r in range(len(rows)))/len(rows)

def spectra(h,a,u,phi):
    """Two independent boundaries of a d=2h all-active input cut.
    Initial two-bit values are 2 for each first-half row and 1 for the others.
    """
    t=a*exp(-u/9.)
    y=(np.arange(1<<h)[:,None]>>np.arange(h))&1
    w=np.prod(np.where(y,sin(t),cos(t)),axis=1)
    K=np.exp(1j*phi*(y@(y+np.roll(y,1,axis=1)).T))
    A=w[:,None]*K*w[None,:]
    p=np.linalg.svd(A,compute_uv=False)**2
    assert abs(p.sum()-1)<1.e-11
    q=np.sort(np.outer(p,p).ravel())[::-1]
    entropy=-float(q[q>0]@np.log2(q[q>0]))
    rank999=int(np.searchsorted(q.cumsum(),.999)+1)
    rank=int(np.sum(q>1.e-20))
    if phi==pi:
        assert rank==4**(h-1)
        if a==pi/4 and u==0.:
            assert abs(entropy-2*(h-1))<1.e-9 and rank999==int(np.ceil(.999*rank))
    return dict(h=h,d=2*h,switches=2*h*h,a=a,u=u,phi=phi,entropy=entropy,r999=rank999,r_num=rank)

def equal(h,d):
    p=sum(1<<(2*k) for k in range(d));return [2*p]*h+[p]*h

def witness(h,d,a,u,phi,L=1):
    rows=equal(h,d);G=graph(rows,2,d,a,u)
    r=0;obs=event(G[0][r],2,rows[r],None)
    full,meta=reduced(G,obs,phi,L,True,cap=20)
    if L==1:
        A=OneRound(G,r,phi)
        assert abs(full-A.prob(obs))<=1.e-9*full+1.e-40
    # Summing over every possible value of a row must give probability 1.
    if L==1:
        assert abs(A.prob({})-1)<1.e-10
    return dict(h=h,d=d,switches=h*d,a=a,u=u,phi=phi,L=L,prob=full,**meta)

def checks():
    from loop_gate.verify import logical
    rng=np.random.default_rng(12055887)
    case=queries=deep=0;errors=[0.]*5
    for h,d,b in [(1,2,2),(1,4,1),(2,2,3),(2,4,2),(2,5,1),(3,3,2),(3,4,1),(4,3,2),(5,2,3)]:
        for col in range(3):
            rows=list(map(int,rng.integers(1<<(d*b),size=2*h)))
            if col==0 and b==2:rows=equal(h,d)
            a=.55 if col!=2 else .91;u=float(col%2);phi=[pi,pi/2,pi/4][col]
            G=graph(rows,b,d,a,u);w=G[0];masks=np.arange(1<<(h*d))
            for L in (1,2,3):
                psi=np.array(logical(rows,b,d,a,u,phi,L));case+=1
                p=abs(psi)**2;errors[0]=max(errors[0],abs(p.sum()-1))
                for r in range(2*h):
                    mask=sum(((masks>>z[0])&1)<<k for k,z in enumerate(w[r]))
                    pm=np.bincount(mask,weights=p,minlength=1<<d)
                    if L==1:
                        op=OneRound(G,r,phi)
                        for x,px in enumerate(pm):
                            query={z[0]:(x>>k)&1 for k,z in enumerate(w[r])}
                            actual=op.prob(query)
                            errors[1]=max(errors[1],abs(px-actual));queries+=1
                    if L>1 and r not in (0,h):continue
                    if L==3 and h*d>10:continue
                    for coords in (list(range(d)),[0,d-1]):
                        if len(coords)==d and h*d>=10 and L>1 and col==0:continue
                        label=rows[r];q=event(w[r],b,label,coords)
                        idx=sum(1<<k for k in coords)
                        z=pm[(np.arange(1<<d)&idx)==0].sum()
                        # For tied pairs unused switches stay at zero with unit probability.
                        value=reduced(G,q,phi,L)
                        errors[2]=max(errors[2],abs(value-z));deep+=1
            if d==4 and h==2 and b==2 and col==0:
                A=np.asarray(logical(rows,b,d,a,u,phi,1)).reshape(16,16)
                z=np.linalg.svd(A,compute_uv=False)**2
                wgt=z[z>0];entropy=-wgt@np.log2(wgt)
                errors[3]=max(errors[3],abs(entropy-spectra(h,a,u,phi)['entropy']))
    # Separate decoded-cell checks for arbitrary row values and ties.
    from loop_gate.build import decode
    rows=[3,44,37,5,37,7];b=2;d=3
    for L in [1,2,3]:
        psi=logical(rows,b,d,L=L);p=abs(np.array(psi))**2
        q=sum(p[i]*np.bincount(decode(rows,b,d,i),minlength=64) for i in range(len(p)))/len(rows)
        v=[pooled_mass(rows,b,d,j,L=L) for j in range(64)]
        errors[4]=max(errors[4],max(abs(q-v)))
    rows=[11,21,32,9,16,47];G=graph(rows,2,3,.55,1.)
    op=OneRound(G,5,pi/2)
    exact=np.array([op.prob({x[0]:(v>>k)&1 for k,x in enumerate(op.w)}) for v in range(8)])
    N=4096
    empirical=np.bincount([op.draw(rng) for _ in range(N)],minlength=8)/N
    assert np.all(abs(empirical-exact)<=6*np.sqrt(exact*(1-exact)/N)+6/N)
    assert max(errors)<1.e-10,errors
    return dict(circuits=case,transfer_entries=queries,cone_events=deep,pooled_entries=192,row_draws=N,max_frequency_error=float(max(abs(empirical-exact))),
                max_errors=dict(zip(['norm','transfer','cone','half_cut_entropy','decoded_pooled'],map(float,errors))))

def study():
    return dict(check=checks(),ranks=[spectra(h,a,u,phi) for h in [2,4,6,8,10]
                        for a,u,phi in [(pi/4,0.,pi),(.55,0.,pi/2),(.55,1.,pi/2),(.55,1.,pi/4)]],
                contractions=[witness(h,d,a,u,p,L) for h,d,a,u,p,L in [
                    (2,4,pi/4,0.,pi,1),(8,16,.55,0.,pi/2,1),
                    (16,32,.55,1.,pi/2,1),(32,64,.55,0.,pi/4,1),
                    (64,128,.55,0.,pi/2,1),(4,4,.55,0.,pi/2,2),
                    (2,4,.55,0.,pi/2,3)]])

def display(db):
    print(db['check'])
    for item in db['ranks']+db['contractions']:print(item)
if __name__=='__main__':
    import contextlib
    path=Path(__file__).with_suffix('.json')
    if '--check' in sys.argv:print(checks())
    elif '--read' in sys.argv:display(json.loads(path.read_text()))
    else:
        q=study();display(q)
        if '--save' in sys.argv:
            path.write_text(json.dumps(q,indent=2)+'\n')
            with path.with_suffix('.txt').open('w') as f,contextlib.redirect_stdout(f):display(q)
        else:
            v=json.loads(path.read_text())
            for x,y in zip(q['ranks'],v['ranks'],strict=True):
                assert x['r999']==y['r999'] and abs(x['entropy']-y['entropy'])<1.e-7
            for x,y in zip(q['contractions'],v['contractions'],strict=True):
                assert abs(x['prob']-y['prob'])<1.e-7*abs(y['prob'])+1.e-34
