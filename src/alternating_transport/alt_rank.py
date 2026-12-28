"""Independent exact Schmidt tests of alternating row and coordinate exchanges."""
import os
for name in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','BLIS_NUM_THREADS'):os.environ[name]='1'
from functools import lru_cache
from pathlib import Path
import math,sys,json
import numpy as np
from scipy.linalg import svd
pi=math.pi
def h(p,q):return float(np.linalg.norm(np.sqrt(np.maximum(p,0.))-np.sqrt(np.maximum(q,0.)))/math.sqrt(2))
@lru_cache(maxsize=96)
def sector(g,w):
    occ=np.array([x for x in range(1<<g) if x.bit_count()==w],dtype=np.int32)
    gates=[]
    for i in range(g-1):
        left=np.flatnonzero(((occ>>i)&3)==2)
        right=np.searchsorted(occ,occ[left]^(3<<i))
        gates.append((left,right))
    bits=((occ[:,None]>>np.arange(g))&1).astype(float)
    return occ,gates+gates[::-1],bits
def vertical(x,g,w,t):
    if not t:return
    c,s=math.cos(t/2),math.sin(t/2)
    for i,j in sector(g,w)[1]:
        x[i],x[j]=c*x[i]-s*x[j],s*x[i]+c*x[j]
def vector(g,x,t,dtype=float):
    w=int(x).bit_count()
    occ=sector(g,w)[0];z=(occ==x).astype(dtype)
    vertical(z,g,w,t)
    v=np.zeros(1<<g,dtype=dtype);v[occ]=z
    return v
def link(X,g,t,phi):
    """Last two axes are the left and right column masks, bit zero first."""
    D=1<<g;c,s=math.cos(t),math.sin(t)
    phase=-1. if phi==pi else 1j if phi==pi/2 else np.exp(1j*phi)
    for i in range(g):
        r=1<<i
        Z=X.reshape(-1,D//(2*r),2,r,D//(2*r),2,r)
        Z[:,:,1,:,:,1,:]*=phase
        if t:
            x=Z[:,:,0,:,:,1,:];y=Z[:,:,1,:,:,0,:]
            # Process by prefixes in batches. At most 2**18 entries per batch if possible.
            k=max(1,2**18//max(1,x.size//(x.shape[0]*x.shape[1])))
            for j in range(0,x.shape[1],k):
                p=x[:,j:j+k];q=y[:,j:j+k]
                z=c*p-s*q
                q[:]=s*p+c*q;p[:]=z
def metrics(weights):
    w=np.sort(weights)[::-1]
    assert abs(w.sum()-1.)<1.e-10,w.sum()
    z=w[w>1.e-28]
    return dict(r999=int(np.searchsorted(w.cumsum(),.999))+1,entropy=float(-z@np.log2(z)),r_tol=int((w>1.e-20).sum()))
def two(g,a,c,phi,same=True,compare=True):
    x=sum(1<<i for i in range(0,g,2));y=x if same else ((1<<g)-1)^x
    q=x.bit_count()+y.bit_count();t=c*a;D=1<<g
    left=vector(g,x,a);right=vector(g,y,a, float if phi==pi else complex)
    J=left[:,None]*right
    link(J,g,t,phi);del left,right
    blocks=[];weights=[]
    for w in range(max(0,q-g),min(g,q)+1):
        A=J[np.ix_(sector(g,w)[0],sector(g,q-w)[0])]
        if compare:
            U,s,V=svd(A,full_matrices=False,check_finite=False)
            blocks.append((w,U,s,V))
        else:s=svd(A,compute_uv=False,check_finite=False)
        weights.extend(s*s)
    del J
    out=dict(g=g,x=x,y=y,a=float(a),c=float(c),phi=float(phi),same=same,**metrics(weights))
    if compare:
        order=np.argsort(-np.array(weights),kind='stable');idx=np.argsort(order);ll=0
        shifts={k:[np.zeros(4),0.,float(np.sum(np.array(weights)[order[:k]]))] for k in [1,4,16,32]}
        truth=np.zeros(4)
        for w,U,s,V in blocks:
            B=sector(g,w)[2];C=sector(g,q-w)[2]
            vertical(U,g,w,-a);vertical(V.T,g,q-w,t);vertical(V.T,g,q-w,-a)
            X=abs((U*s)@V)
            overlap=(B@C.T)/g
            def pool(P):
                z=float((P*overlap).sum());mass=P.sum();l=w/g*mass;r=(q-w)/g*mass
                return np.array([mass-l-r+z,l-z,r-z,z])
            truth+=pool(X*X)
            for k in shifts:
                rt=np.flatnonzero(idx[ll:ll+len(s)]<k)
                if len(rt):
                    keep=abs((U[:,rt]*s[rt])@V[rt])
                    shifts[k][0]+=pool(keep*keep);shifts[k][1]+=np.sum((X-keep/np.sqrt(shifts[k][2]))**2)
                else:shifts[k][1]+=np.sum(X*X)
            ll+=len(s)
        assert abs(sum(truth)-1)<1.e-10
        out['pooled']=truth.tolist()
        out['shifts']={str(k):dict(pooled=h(truth,p/m),joint=float(np.sqrt(over/2)),discarded=float(max(0.,1.-m))) for k,(p,over,m) in shifts.items()}
    return out
def twocases():
    for g in (2,4,6,8,10,12):
        for a,c,phi in [(1.3,0.,pi),(1.3,.5,pi),(pi/2,.5,pi),(1.3,1.,pi),(1.3,.5,pi/2),(.36,.5,pi)]:
            if g==12 and phi!=pi:continue
            yield g,a,c,phi,True,True
        if g<=10:yield g,1.3,.5,pi,False,True
def twoshow(r):
    print('g',r['g'],'a %.3f c %.3f phi %.3f'%(r['a'],r['c'],r['phi']),int(r['same']),'r999',r['r999'],'of',2**r['g'],'S %.5f'%r['entropy'],
        *['b%s (joint,pooled,discard) %.6g %.6g %.6g'%(k,v['joint'],v['pooled'],v['discarded']) for k,v in r.get('shifts',{}).items() if k in ('4','16')],flush=True)

def chain(g,cols,d,a,u,c,phi):
    """Reduced state of the active column, propagated one link at a time.
    Each memory factor M yields rho=M M^dagger within one charge sector.
    """
    D=1<<g
    dtype=float if phi==pi else complex
    idx=[sector(g,w)[0] for w in range(g+1)]
    def angle(k):return a*2.**(-u*(k//d))
    q=cols[0].bit_count()
    modes={q:vector(g,cols[0],a,dtype)[idx[q],None]}
    results=[]
    for k,y in enumerate(cols[1:]):
        t=c*angle(k);v=vector(g,y,angle(k+1),dtype);w=y.bit_count()
        rho=[np.zeros((len(ix),len(ix)),dtype=dtype) for ix in idx]
        for l,M in modes.items():
            total=l+w
            for start in range(0,M.shape[1],16):
                block=M[:,start:start+16]
                X=np.zeros((block.shape[1],D,D),dtype=dtype)
                X[:,idx[l],:]=block.T[:,:,None]*v
                link(X,g,t,phi)
                for h2 in range(max(0,total-g),min(g,total)+1):
                    ix=idx[h2]
                    Z=X[:,idx[total-h2][:,None],ix].reshape(-1,len(ix))
                    rho[h2]+=Z.T@Z.conj()
                del X
        modes={};weights=[]
        for l,P in enumerate(rho):
            if not P.any():continue
            vals,U=np.linalg.eigh(P)
            assert vals[0]>-1e-12,vals[0]
            keep=vals>1e-16
            if not keep.any():continue
            weights.extend(vals[keep])
            M=U[:,keep]*np.sqrt(vals[keep])
            vertical(M,g,l,t)
            modes[l]=M
        stats=metrics(weights);stats.pop('r_tol')
        stats['discard16']=max(0.,1.-float(sum(sorted(weights,reverse=True)[:16])))
        results.append(stats)
    return dict(g=g,d=d,m=len(cols),a=a,u=u,c=c,phi=phi,cols=cols,cuts=results)
def chaincases():
    for g in [2,4,6,8]:
        x=sum(1<<i for i in range(0,g,2))
        rand=np.random.default_rng(2012+g).integers(1<<g,size=12).tolist()
        for c in [0.,.5,1.]:
            yield g,[x]*12,12,1.3,0.,c,pi
        yield g,rand,6,1.3,.5,.5,pi
        if g<=6:yield g,rand,6,1.3,.5,.5,pi/2
def chainshow(r):
    print('g',r['g'],'m',r['m'],'a %.3f c %.3f phi %.3f'%(r['a'],r['c'],r['phi']),('uniform' if len(set(r['cols']))==1 else 'random'),'r999',*[x['r999'] for x in r['cuts']],'entropy max %.5f'%max(x['entropy'] for x in r['cuts']),flush=True)
@lru_cache(maxsize=12)
def vertical_matrix(g,t):
    return np.array([vector(g,j,t) for j in range(1<<g)]).T
def dense(g,cols,d,a,u,c,phi,rank=None):
    """All output probabilities. Optional Schmidt truncation after every link."""
    D=1<<g
    dtype=float if phi==pi else complex
    def angle(k):return a*2.**(-u*(k//d))
    S=vector(g,cols[0],a,dtype)[None]
    cuts=[]
    for k,y in enumerate(cols[1:]):
        t=c*angle(k)
        v=vector(g,y,angle(k+1),dtype)
        X=S[:,:,None]*v;link(X,g,t,phi)
        Y=X.reshape(-1,D)
        P=Y.T@Y.conj()
        pairs=[]
        for w in range(g+1):
            ix=sector(g,w)[0]
            vals,U=np.linalg.eigh(P[np.ix_(ix,ix)])
            for ev,col in zip(vals,U.T):
                if ev<=1.e-16:continue
                z=np.zeros(D,dtype=dtype);z[ix]=col
                pairs.append((ev,z))
        pairs.sort(key=lambda p:-p[0])
        cuts.append(metrics([p[0] for p in pairs]))
        if rank and rank<len(pairs):
            U=np.array([p[1] for p in pairs[:rank]]).T
            Y[:]=(Y@U.conj())@U.T
            Y/=np.linalg.norm(Y)
        z=np.einsum('ij,bjk,lk->bil',vertical_matrix(g,-angle(k)),X,vertical_matrix(g,t),optimize=True)
        S=z.reshape(-1,D)
    F=S@vertical_matrix(g,-angle(len(cols)-1)).T
    P=abs(F.ravel())**2
    assert abs(np.sum(P)-1)<1.e-10
    return P,cuts
def row_values(index,r,g,m,d):
    b=m//d
    return sum(((index>>((m-1-k)*g+r))&1)<<((k%d)*b+k//d) for k in range(m))
def pooled(P,g,m,d):
    ids=np.arange(len(P),dtype=np.int32)
    return sum(np.bincount(row_values(ids,r,g,m,d),weights=P,minlength=1<<m) for r in range(g))/g
def dense_run(g,cols,d,a,u,c,phi):
    args=(g,cols,d,a,u,c,phi)
    m=len(cols);P,cuts=dense(*args);Q=pooled(P,g,m,d)
    cuts2=chain(*args)['cuts']
    for cut,ref in zip(cuts,cuts2):
        assert abs(cut['entropy']-ref['entropy'])<1e-10 and cut['r999']==ref['r999']
        cut.pop('r_tol')
    rr={}
    for k in [1,4,8,16]:
        if k>=(1<<g):continue
        A,_=dense(*args,rank=k);B=pooled(A,g,m,d)
        rr[str(k)]=dict(joint=h(P,A),pooled=h(Q,B))
    return dict(g=g,m=m,d=d,a=a,u=u,c=c,phi=phi,cols=cols,cuts=cuts,shifts=rr)
def densecases():
    for g,d,b in [(4,2,2),(4,5,1),(5,4,1),(6,3,1)]:
        m=d*b;x=sum(1<<i for i in range(0,g,2));rng=np.random.default_rng(432+g*99+m)
        rand=rng.integers(1<<g,size=m).tolist()
        for c in [0.,.5,1.]:
            yield g,[x]*m,d,1.3,0.,c,pi
        yield g,rand,d,1.3,.5,.5,pi
        yield g,rand,d,1.3,.5,.5,pi/2
def denseshow(r):
    print('g',r['g'],'m',r['m'],'d',r['d'],'a %.3f c %.3f phi %.3f'%(r['a'],r['c'],r['phi']),('uniform' if len(set(r['cols']))==1 else 'random'),'r999',*[x['r999'] for x in r['cuts']],*['b%s (joint,pooled) %.6g %.6g'%(k,v['joint'],v['pooled']) for k,v in r['shifts'].items()],flush=True)
def check():
    """Compare all outputs against an independent, conditionally normalized circuit."""
    from alternating import Grid,Rule,run
    err=0.;num=0
    for g,d,b in [(3,2,1),(3,3,1),(3,2,2),(4,3,1)]:
        m=d*b
        for phi,mode in [(pi,'pi'),(pi/2,'half')]:
            for c in (0.,.5,1.):
                cols=np.random.default_rng(8991+g*99+m).integers(1<<g,size=m).tolist()
                a=1.3;u=.5;grid=Grid(d,b)
                f,cuts=dense(g,cols,d,a,u,c,phi)
                ids=np.arange(len(f),dtype=np.int32)
                start=sum(x<<(g*(m-1-k)) for k,x in enumerate(cols))
                rows=np.array([row_values(start,r,g,m,d) for r in range(g)])
                forced=np.array([row_values(ids,r,g,m,d) for r in range(g)]).T
                exact=run(grid,Rule(mode,g,a,u,c),np.broadcast_to(rows,forced.shape),forced=forced)
                diff=float(np.max(abs(f-exact)));err=max(err,diff);num+=len(f)
                assert diff<1.e-11,(diff,g,d,b,phi,c)
    for g in (2,4,6):
        x=sum(1<<i for i in range(0,g,2))
        for phi in (pi,pi/2):
            for same in (True,False):
                R=two(g,1.3,.5,phi,same)
                P,cs=dense(g,[x,x if same else x^(2**g-1)],2,1.3,0.,.5,phi)
                diff=np.max(abs(np.array(R['pooled'])-pooled(P,g,2,2)))
                assert diff<1e-10 and abs(cs[0]['entropy']-R['entropy'])<1e-10
    print('Matched',num,'forced probabilities. Maximum absolute difference %.3g'%err,flush=True)
    return dict(probabilities=num,max_error=err)

def one_particle(g,t):
    R=np.eye(g)
    vertical(R,g,1,t)
    return R
def easy_formula(g,a,c):
    """Input masks 0 and (2**g−1). Return pooled probabilities and the one-particle matrix."""
    b=c*a;A=one_particle(g,-a);R=A@one_particle(g,b)@A
    q=np.sin(b)**2;rho=np.mean(np.diag(R)**2)
    z=q*(1-q)*(1-rho)
    return np.array([z,q-z,1-q-z,z]),R
def easy_check():
    err_h=0.;err_p=0.;err_s=0.;n=0
    for g in (2,3,4,5,6,7,8):
        for a,c,phi in [(pi/2,.5,pi),(1.3,.5,pi/2),(1.3,1.,pi),(.36,.5,pi)]:
            P,cuts=dense(g,[0,(1<<g)-1],2,a,0.,c,phi)
            q,R=easy_formula(g,a,c)
            err_h=max(err_h,h(pooled(P,g,2,2),q))
            if a==pi/2:
                err_s=max(err_s,abs(cuts[0]['entropy']-g))
                assert cuts[0]['r999']==math.ceil(.999*2**g)
            if g<=6:
                b=c*a
                for w in range(g+1):
                    ix=sector(g,w)[0];lst=[np.flatnonzero((x>>np.arange(g))&1) for x in ix]
                    mass=(math.cos(b)**(g-w)*math.sin(b)**w)**2
                    for x,i in zip(ix,lst):
                        for z,j in zip(ix,lst):
                            p=mass*np.linalg.det(R[np.ix_(i,j)])**2
                            err_p=max(err_p,abs(p-P[(x<<g)+((1<<g)-1-z)]));n+=1
    err_h=float(err_h);err_s=float(err_s);err_p=float(err_p)
    assert max(err_h,err_p,err_s)<1e-10,(err_h,err_p,err_s)
    print('Easy family. Max pooled H %.3g, entropy error %.3g, max absolute determinant probability error %.3g over %d checks'%(err_h,err_s,err_p,n))
    return dict(max_pooled_h=err_h,max_entropy_error=err_s,max_determinant_error=err_p,determinant_checks=n)

def mps(g,cols,d,a,u,c,phi,rank=None):
    """Sequential Schmidt expansion. Keep a fixed number of vectors after each link."""
    D=1<<g
    def angle(k):return a*2.**(-u*(k//d))
    dtype=float if phi==pi else complex
    U=vector(g,cols[0],a,dtype)[:,None];lam=np.array([1.])
    hops=[];cuts=[]
    for k,y in enumerate(cols[1:]):
        t=c*angle(k)
        X=np.ascontiguousarray(U.T[:,:,None]*vector(g,y,angle(k+1),dtype))
        link(X,g,t,phi)
        Z=(np.sqrt(lam)[:,None,None]*X).reshape(-1,D)
        P=Z.T@Z.conj();pairs=[]
        for w in range(g+1):
            ix=sector(g,w)[0]
            vals,Q=np.linalg.eigh(P[np.ix_(ix,ix)])
            for ev,col in zip(vals,Q.T):
                if ev<=1.e-16:continue
                z=np.zeros(D,dtype=dtype);z[ix]=col
                pairs.append((ev,z,w))
        pairs.sort(key=lambda p:-p[0])
        cuts.append(metrics([e for e,v,w in pairs])['r999'])
        L=pairs[:rank]
        lam=np.array([e for e,v,w in L])
        U=np.array([v for e,v,w in L]).T
        A=vertical_matrix(g,-angle(k))@(X@U.conj())/math.sqrt(lam.sum())
        hops.append((A,np.array([w for e,v,w in L])))
        lam/=lam.sum()
        U=vertical_matrix(g,t)@U
    A=vertical_matrix(g,-angle(len(cols)-1))@U
    hops.append((A.T[:,:,None],np.array([0])))
    return hops,cuts

def contract(g,hops,d):
    """Read each row marginal separately, retaining only equal-charge bra and ket."""
    m=len(hops);b=m//d;D=1<<g;probs=np.ones((g,1,1))
    ip=jp=np.array([0])
    for k,(A,charge) in enumerate(hops):
        op,oq=np.where(charge[:,None]==charge)
        result=np.empty((g,1<<(k+1),len(op)),dtype=A.dtype)
        for r in range(g):
            for bit in (0,1):
                T=A[:,((np.arange(D)>>r)&1)==bit]
                # Sum over the other g-1 finalised bits.
                tr=np.einsum('ink,jnl->ijkl',T,T.conj(),optimize=True)
                C=tr[ip[:,None],jp[:,None],op,oq]
                result[r,bit::2]=probs[r]@C
        probs=result;ip,jp=op,oq
    assert np.max(abs(probs.imag))<1e-10
    p=probs.real.mean(0).ravel();assert abs(p.sum()-1)<1e-10 and min(p)>-1e-10
    ids=np.arange(len(p))
    ix=sum(((ids>>(m-1-k))&1)<<((k%d)*b+k//d) for k in range(m))
    return np.bincount(ix,weights=np.maximum(p,0))
def mps_check():
    err=0.;num=0
    for g,d,b in [(2,4,2),(4,3,1),(3,2,2),(4,2,2)]:
        cols=np.random.default_rng(g*987+d).integers(1<<g,size=d*b).tolist()
        for phi in (pi,pi/2):
            for rank in (None,4):
                args=g,cols,d,1.3,.5,.5,phi,rank
                p,cs=dense(*args)
                hops,cuts=mps(*args);q=contract(g,hops,d)
                err=max(err,h(pooled(p,g,d*b,d),q));num+=1
                assert all(r['r999']==v for r,v in zip(cs,cuts))
    print('Compared',num,'MPS and dense pooled distributions. Maximum H %.3g'%err)
    assert err<1.e-8,err
    return dict(groups=num,max_h=err)
def inputs4():
    import trials,truth
    from roots import Grid
    for j,(case,d,b) in enumerate(trials.CASES):
        if d*b!=12:continue
        grid=Grid(d,b)
        for i in range(4):
            seed=149734002+j*989+i
            if case.startswith('sign'):data=trials.sample(case,grid,4,seed)[0]
            else:data=truth.data(case,grid,4,seed)
            ids=grid.labels(data)
            cols=[int(sum(((y>>((k%d)*b+k//d))&1)<<r for r,y in enumerate(ids))) for k in range(12)]
            yield case,seed,d,cols
def suite(settings):
    outputs=[];seen={}
    for key,v in settings.items():
        a,u,c,phi=v
        res=[]
        for case,seed,d,cols in inputs4():
            name=(seed,a,u,c,phi)
            if name in seen:res.append(seen[name]);continue
            args=4,cols,d,a,u,c,phi
            hops,cuts=mps(*args)
            p=contract(4,hops,d)
            errors={}
            for r in (1,2,4,8):
                hops,_=mps(*args,rank=r)
                q=contract(4,hops,d)
                errors[str(r)]=h(p,q)
            result=dict(case=case,seed=seed,d=d,cols=cols,cuts=cuts,errors=errors)
            res.append(result);seen[name]=result
        row=dict(key=key,a=a,u=u,c=c,phi=phi,groups=res)
        outputs.append(row)
        suiteshow(row)
    return outputs
def suiteshow(row):
    results=row['groups'];cuts=[max(t['cuts']) for t in results]
    print(row['key'],'g4 m12,',len(results),'groups. Mean peak r999 %.4f'%np.mean(cuts),*['rank %d (mean pooled H, max) %.6g %.6g'%(r,np.mean(xs),max(xs)) for r in (1,2,4,8) for xs in [[t['errors'][str(r)] for t in results]]],flush=True)
def settings():
    s=dict(stress=(1.3,0.,.5,pi),vertical=(1.3,0.,0.,pi))
    v=json.loads(Path('alt_study_cal.json').read_text())
    for n,c in v['policy'].items():
        for key in ('coh4','active_coh4'):
            rule,l=c[key]
            assert rule['g']==4 and rule['mode'] in ('pi','half')
            s[key+'_'+str(n)]=(rule['a'],rule['u'],rule['c'],pi if rule['mode']=='pi' else pi/2)
    return s

def basic():
    result=dict(checked=check(),analytic=easy_check(),mps_check=mps_check(),two=[],chain=[],dense=[])
    for cases,method,show,label in [(twocases,two,twoshow,'two'),(chaincases,chain,chainshow,'chain'),(densecases,dense_run,denseshow,'dense')]:
        for args in cases():
            row=method(*args);result[label].append(row);show(row)
    return result
def transfer():
    from alternating import fitted
    import truth
    from roots import Grid
    d,b,g=4,3,8
    grid=Grid(d,b);seed=149735980
    ids=grid.labels(truth.data('mixture',grid,g,seed))
    cols=[int(sum(((y>>((k%d)*b+k//d))&1)<<r for r,y in enumerate(ids))) for k in range(12)]
    cache={};rows=[]
    for n in (256,4096,65536):
        rule,l=fitted(n,'transfer8')
        if rule not in cache:
            cache[rule]=chain(g,cols,d,rule.a,rule.u,rule.c,rule.phi())
        r=dict(cache[rule],n=n,seed=seed,law='mixture',blend=l)
        rows.append(r);print('Transfer',n,flush=True);chainshow(r)
    return rows
def report(db):
    for k in ('checked','analytic','mps_check'):print(k,db[k])
    for k,show in [('two',twoshow),('chain',chainshow),('dense',denseshow),('suite',suiteshow),('transfer',chainshow)]:
        for r in db[k]:show(r)
def run_main():
    import contextlib
    data=Path('alt_rank.json')
    if '--read' in sys.argv:
        report(json.loads(data.read_text()));return
    if '--check' in sys.argv:
        check();easy_check();mps_check();return
    result=basic();result['suite']=suite(settings());result['transfer']=transfer()
    if '--save' in sys.argv:
        data.write_text(json.dumps(result,indent=1)+'\n')
        with Path('alt_rank.txt').open('w') as stream,contextlib.redirect_stdout(stream):report(result)
    else:
        ref=json.loads(data.read_text())
        for k in ('two','chain','dense','suite','transfer'):
            for a,b in zip(result[k],ref[k],strict=True):
                if k=='suite':
                    assert a['key']==b['key']
                    for u,v in zip(a['groups'],b['groups'],strict=True):
                        assert u['cuts']==v['cuts']
                else:
                    for u,v in zip(a.get('cuts',[a]),b.get('cuts',[b]),strict=True):
                        assert u['r999']==v['r999'] and abs(u['entropy']-v['entropy'])<1.e-8
        print('Ranks and entropies match archived tests.')
if __name__=='__main__':run_main()
