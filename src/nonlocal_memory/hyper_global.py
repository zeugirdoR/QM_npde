"""Exact all-partner, all-mode signed means in linear arithmetic for the two-class graph."""
from hyper_study import *
def cross(a,b):return 1-2*((a+b+a*b+1)%2)
def global_means(theta,phi,eta):
    x=np.asarray(theta);m=len(x);par=np.arange(m)%2
    if x.shape!=(m,4) or m<2 or np.max(abs(x))>=pi/2:raise ValueError('Use m by 4 finite angles of magnitude below pi/2.')
    sn=np.sin(x);p=np.sin(.5*x)**2
    u=sn[:,0]*sn[:,2];v=sn[:,1]*sn[:,3];ans=np.zeros(m)
    # Group partners by the two parity classes. Compute rank-one products, then
    # contract over the second endpoint, explicitly removing self-pairs.
    for A in (0,1):
        I=np.flatnonzero(par==A)
        D=eta*cross(A,par)[:,None]*np.array([1.,-1.,1.])
        C=1.+p[:,1:]*np.expm1(1j*D)
        L=C.prod(axis=0)
        own=1.+p[I,1:]*np.expm1(1j*phi)
        ax=L[None,:]*own/C[I]
        f2=np.imag(np.exp(.5j*phi)*L[1]/C[I,1])
        for B in (0,1):
            J=np.flatnonzero(par==B)
            d=eta*cross(A,B)
            a1,a3=ax[:,0]*np.exp(.5j*d),ax[:,2]*np.exp(.5j*d)
            b1,b3=1./C[J,0],1./C[J,2]
            leaf=[(a1*np.conj(a3),b1*np.conj(b3)),(-a1*a3,b1*b3)]
            for t2,t3 in product([-1,1],repeat=2):
                F=eta*((1+t3)*cross(par,B)-t2*cross(par,A))
                H=1.+p[:,0]*np.expm1(1j*F)
                ha=np.exp(.5j*((1+t3)*d+t2*phi))*H.prod()/H[I]
                hb=(1.+p[J,0]*np.expm1(1j*((1+t3)*phi-t2*eta*cross(B,A))))/H[J]
                for left,right in leaf:
                    for U,V in [(ha,hb),(np.conj(ha),np.conj(hb))]:
                        Y=V*right*v[J]
                        val=Y.sum()-Y if A==B else Y.sum()
                        ans[I]+=np.real(left*U*val)*u[I]*f2/16
    return ans/(m-1)
def bound(x,eta):
    # Each unflipped leaf supplies this visibility bound for |phi|=|eta|.
    return float(min(0.,-(np.sin(x[:,1:])**2).sum()*np.sin(eta/2)**2/2+1.5*np.sin(eta/2)**2))
def check():
    import hyper_sim as ref
    rng=np.random.default_rng(2535);err=0.;count=0
    for m in (2,3,4,5,7,11):
        for phi,eta in [(1.23,.71),(.52,-.91)]:
            x=rng.uniform(-1.55,1.55,(m,4));z=global_means(x,phi,eta);w=np.zeros(m)
            G=matrix(phi,eta,m=m)
            for mask in range(8):
                P=np.zeros((4*m,4*m))
                for a,b,t in edges(G,mask):P[a,b]=P[b,a]=t
                for i,j in product(range(m),repeat=2):
                    if i!=j:
                        w[i]+=-(-1)**mask.bit_count()*ref.exact_cp(x.ravel(),P,[4*i,4*i+2,4*j+1,4*j+3],np.arange(0,4*m,4))/(8*(m-1));count+=1
            err=max(err,float(abs(z-w).max()))
            if m==3:err=max(err,float(abs(z-run(x[None],G,0).sum(-1)[0]/2).max()))
    assert err<1.e-13
    return dict(terms=count,error=err)
def one(row):
    g,X,W=ds.data(row);w=W.mean(0);src=source(g,X);r=fitted(row['n']);x=angles(src,r).reshape(-1,4);m=len(x)
    res={'pilot':H(src[0],w)};amp={}
    for name,eta in [('fixed',r.eta),('scaled',r.eta*np.sqrt(3/m)),('weak',r.eta*np.sqrt(3/m))]:
        phi=eta if name=='weak' else r.phi
        z=global_means(x,phi,eta)
        amp[name]=[float(abs(z).max()),float(np.linalg.norm(z)/np.sqrt(m))]
        res[name]=H(decode(src,r,z.reshape(-1,3)),w)
        if name=='scaled':
            res['scaled_boost']=H(decode(src,replace(r,gain=r.gain*m/3),z.reshape(-1,3)),w)
    l=bound(x,r.eta)
    assert amp['fixed'][0]<=np.exp(l)+1.e-250
    return dict(row,res=res,amplitude=amp,log_bound=l)
def stats(rows):
    for k in rows[0]['res']:print(k,mean(rows,k),interval(rows,k,'pilot'))
    for k in rows[0]['amplitude']:
        z=np.array([r['amplitude'][k] for r in rows]);print(k,'max',z[:,0].max(),'median rms',np.median(z[:,1]))
    print('max bound',np.exp(max(r['log_bound'] for r in rows)))
if __name__=='__main__':
    print(check(),flush=True)
    if '--read' in sys.argv:rows=read('global')
    else:
        with ProcessPoolExecutor(int(os.environ.get('HYPER_WORKERS','10'))) as pool:
            rows=list(pool.map(one,get()+get('repeat')))
        if '--save' in sys.argv:Path('hyper_global.json').write_text(json.dumps(rows))
        else:
            for a,b in zip(rows,read('global'),strict=True):
                assert a['seed']==b['seed'] and max(abs(v-b['res'][k]) for k,v in a['res'].items())<1.e-9
    stats(rows)
