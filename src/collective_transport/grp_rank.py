"""Two-column cut spectrum and visible law checks for the collective circuit."""
import os
for name in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','BLIS_NUM_THREADS']:os.environ[name]='1'
from functools import lru_cache
from pathlib import Path
import math,sys,json
import numpy as np
from grprank_transfer import RowTransfer,check as transfer_check
from scipy.linalg import svd,eigh
pi=math.pi
@lru_cache(maxsize=5)
def sector(g,w):
    occ=np.array([x for x in range(1<<g) if x.bit_count()==w])
    ld={x:i for i,x in enumerate(occ)}
    gates=[]
    for i in range(g-1):
        ii=np.flatnonzero(((occ>>i)&3)==2)
        jj=np.array([ld[x^(3<<i)] for x in occ[ii]],dtype=int)
        gates.append((ii,jj))
    B=(occ[:,None]>>np.arange(g))&1
    return occ,ld,gates+gates[::-1],B
def forward(g,x,a):
    occ,ld,gates,B=sector(g,x.bit_count())
    v=np.zeros(len(occ));v[ld[x]]=1.
    c,s=math.cos(a/2),math.sin(a/2)
    for i,j in gates:
        v[i],v[j]=c*v[i]-s*v[j],s*v[i]+c*v[j]
    return v
def backward(g,x,a,X,stochastic=False):
    occ,ld,gates,B=sector(g,x.bit_count())
    c,s=math.cos(a/2),math.sin(a/2)
    for i,j in gates[::-1]:
        if stochastic:
            delta=s**2*(X[j]-X[i])
            X[i]+=delta;X[j]-=delta
        else:X[i],X[j]=c*X[i]+s*X[j],c*X[j]-s*X[i]
def h(P,Q):return float(np.linalg.norm(np.sqrt(np.maximum(P,0.))-np.sqrt(np.maximum(Q,0.)))/math.sqrt(2))
def pool(table,g,x,y):
    B=sector(g,x.bit_count())[3];C=sector(g,y.bit_count())[3]
    q=np.einsum('ir,ij,jr->',B,table,C,optimize=True)/g
    t=x.bit_count()/g;u=y.bit_count()/g
    return np.array([1-t-u+q,t-q,u-q,q])
def run(g,a,phi,same=True,compare=True):
    x=sum(1<<i for i in range(0,g,2));y=x if same else ((1<<g)-1)^x
    left=forward(g,x,a);right=forward(g,y,a)
    v=np.array([i.bit_count() for i in range(1<<g)],dtype=np.int8)
    ix=sector(g,x.bit_count())[0];jy=sector(g,y.bit_count())[0]
    b=ix[:,None]&jy
    p=v[b];del b
    J=np.array([1.,-1.])[p%2] if phi==pi else np.array([1.,1j,-1.,-1j])[p%4]
    del p
    J*=left[:,None];J*=right[None,:]
    if phi==pi and same and not compare:
        s=np.sort(abs(eigh(J,check_finite=False,eigvals_only=True,overwrite_a=True)))[::-1]
    else:U,s,V=svd(J,full_matrices=False,check_finite=False)
    zz=s**2;assert abs(zz.sum()-1)<1e-11
    rank=int(np.searchsorted(zz.cumsum(),.999))+1
    z0=zz[zz>1e-28]
    out=dict(g=g,x=x,y=y,a=float(a),phi=float(phi),same=same,dim=len(zz),r999=rank,entropy=float(-(z0*np.log2(z0)).sum()),r_tol=int((s>1.e-10).sum()))
    if compare:
        backward(g,x,a,J);backward(g,y,a,J.T)
        truth=abs(J)**2;q=pool(truth,g,x,y)
        out['pooled']=q.tolist();out['shifts']={}
        for k in [1,4,16,32]:
            k0=min(len(s),k)
            approx=(U[:,:k0]*s[:k0])@V[:k0]
            backward(g,x,a,approx);backward(g,y,a,approx.T)
            P=abs(approx)**2;P/=P.sum()
            out['shifts'][str(k)]=dict(joint=h(truth,P),pooled=h(q,pool(P,g,x,y)),discarded=float(zz[k0:].sum()))
    return out
def show(z):
    print('g',z['g'],'pattern',('same' if z['same'] else 'opposite'),'a %.6g phi %.6g'%(z['a'],z['phi']),
        'r999 %d / %d  S %.5g'%(z['r999'],z['dim'],z['entropy']),
        *['b%s H(joint,pooled) %.6g %.6g'%(k,item['joint'],item['pooled']) for k,item in z.get('shifts',{}).items() if k in ['4','16','32']],flush=True)
def cases():
    for g in [4,6,8,10,12]:
        for a in [.36,1.3,pi/2,2.1,2.65,pi]:
            for phi in [pi,pi/2]:yield g,a,phi,True,(a in [.36,1.3,pi/2,2.1] and g<=12)
        yield g,1.3,pi,False,True
    for a in [.36,1.3,pi/2,2.1,2.65]:
        yield 14,a,pi,True,False
def rank_check(rows):
    worst=0.;num=0
    for r in rows:
        g=r['g'];x,y=r['x'],r['y']
        if 'pooled' in r and g<=6:
            X=[((x>>j)&1)|(((y>>j)&1)<<1) for j in range(g)]
            op=RowTransfer(X,2,1,r['a'],0.,r['phi'])
            pm=[op.pooled(z) for z in range(4)]
            err=max(abs(np.asarray(pm)-r['pooled']))
            worst=max(worst,err);num+=1
    print('Rank vs determinant pooled check',num,worst)
    assert worst<1.e-10
    return dict(tests=num,maximum=float(worst))
def wide_check():
    rng=np.random.default_rng(30022942)
    wide=[]
    for g,m,b in [(4,40,4),(6,24,3),(8,12,1),(10,6,2)]:
        X=list(map(int,rng.integers(1<<m,size=g)));a=1.3;u=.7;phi=pi/2
        op=RowTransfer(X,m,b,a,u,phi)
        r=int(rng.integers(g))
        val=op.sample(rng,row=r)
        prob=op.prob(r,val)
        forced=op.sample(rng,row=r,force=val)[0]
        event=op.pooled(val,mask=3)
        norm=sum(op.pooled(y,mask=3) for y in range(4))
        assert abs(norm-1.)<1e-10 and abs(forced-prob)<1.e-10
        wide.append(dict(g=g,m=m,b=b,a=a,u=u,phi=phi,rows=X,r=r,z=val,p=prob,mask3=event,norm=norm))
        print('Wide consistency',g,m,r,val,prob,event,norm,flush=True)
        del op
    return wide
def main():
    f=Path(__file__).with_suffix('.json')
    if '--read' in sys.argv:
        db=json.loads(f.read_text())
        for z in db['rank']:show(z)
        print(db['rank_checks']);print(db['transfer_checks']);print(db['wide']);return
    if '--check' in sys.argv:
        transfer_check()
        rank_check([run(*args) for args in cases() if args[0]<=6])
        wide_check();return
    rows=[]
    for arg in cases():
        z=run(*arg);rows.append(z);show(z)
    db=dict(rank=rows,rank_checks=rank_check(rows),transfer_checks=transfer_check(),wide=wide_check())
    if '--save' in sys.argv:f.write_text(json.dumps(db,indent=1))
    else:
        ref=json.loads(f.read_text())
        for rec,tgt in zip(rows,ref['rank'],strict=True):
            assert rec['r999']==tgt['r999'] and abs(rec['entropy']-tgt['entropy'])<1.e-8
            for k,w in rec.get('shifts',{}).items():
                # SVD bases at degeneracies and cuts may differ. Check retained weight.
                assert abs(w['discarded']-tgt['shifts'][k]['discarded'])<1.e-8
        for rec,tgt in zip(db['wide'],ref['wide'],strict=True):
            assert rec['z']==tgt['z'] and abs(rec['p']-tgt['p'])<1.e-9
if __name__=='__main__':main()
