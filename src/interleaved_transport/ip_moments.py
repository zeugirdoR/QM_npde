"""Independent fixed-charge study of one-bit marginals with separated phase stages.
Run python ip_moments.py to verify stored results, --save to regenerate."""
import os
for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[name]='1'
import numpy as np
import json,sys,math
from pathlib import Path

def stages(m,a,r,u=0.,b=1):
    return [(i,(a*(-1 if r%2 and i%2==0 else 1)*2.**(-u*(i//(2*(m//b))))
                *(1.+.35*math.sin((2*r+i%2)*(i+1)))))
            for parity in (0,1) for i in range(parity,2*m-1,2)]

def sectors(m):
    w=np.arange(4**m)
    count=np.array([i.bit_count() for i in range(4**m)])
    for wght in range(2*m+1):
        z=w[count==wght]
        en=count[z&(z>>1)]
        sites=np.arange(0,2*m,2)
        A=(z[:,None]>>sites)&1
        pairs=[]
        for i in range(2*m-1):
            row=np.flatnonzero(((z>>i)&3)==1)
            col=np.searchsorted(z,z[row]^(3<<i))
            pairs.append((row,col))
        yield z,en,A,pairs

def marginals(m,a,K,phi,u=0.,b=1):
    f=np.empty((K,4**m,m))
    g=np.empty_like(f)
    # Four population laws times the cell count, for eta=0, +1, -1, .6.
    D=1<<m
    eta=np.array([0.,1.,-1.,.6])
    laws=np.zeros((K,D,len(eta)))
    for labels,energy,A,pairs in sectors(m):
        cell=A@(1<<np.arange(m))
        B=(labels[:,None]>>np.arange(1,2*m,2))&1
        weights=((1+(-1)**A.sum(1)[:,None]*eta)*(1+(-1)**B.sum(1)[:,None]*eta))/D
        phase=np.exp(1j*phi*energy)
        if np.max(abs(phase.imag))<1.e-13:phase=phase.real
        U=np.eye(len(labels),dtype=phase.dtype)
        T=np.eye(len(labels))
        def rotate(i,theta):
            ii,jj=pairs[i]
            c,s=math.cos(theta),math.sin(theta)
            x,y=U[ii],U[jj]
            U[ii]=c*x+s*y
            U[jj]=c*y-s*x
            d=s*s*(T[jj]-T[ii])
            T[ii]+=d
            T[jj]-=d
        for r in range(K):
            gates=stages(m,a,r,u,b)
            for i,t in gates:rotate(i,t)
            U*=phase[:,None]
            for i,t in reversed(gates):rotate(i,-t)
            P=abs(U)**2
            assert abs(1-P.sum(0)).max()<1e-12 and abs(1-T.sum(0)).max()<1e-12
            f[r,labels]=P.T@A
            g[r,labels]=T.T@A
            overlap=P@weights
            for i in range(len(eta)):
                laws[r,:,i]+=np.bincount(cell,weights=overlap[:,i],minlength=D)
    return f,g,laws

def mobius(f):
    """Input shape (4**m,m) in chain order. Output max abs coefficient by degree."""
    z=f.copy()
    m=f.shape[1]
    for i in range(2*m):
        p=z.reshape(-1,2,1<<i,m)
        p[:,1]-=p[:,0]
    count=np.array([i.bit_count() for i in range(4**m)])
    return np.array([abs(z[count==k]).max() for k in range(2*m+1)])

def parity(m,F):
    """d=m bits. Input p_eta proportional to one plus eta times its parity sign."""
    z=np.arange(4**m)
    mask=(4**m-1)//3
    A=np.array([(-1)**int(i&mask).bit_count() for i in z])
    B=np.array([(-1)**int((i>>1)&mask).bit_count() for i in z])
    return np.stack(((A+B)@F,(A*B)@F))/len(z)

def midpoint(m,a,K):
    """Exact conditional bit means from dephasing at each phase sheet."""
    N=2*m
    G=np.eye(N);J=np.eye(N);out=[]
    for r in range(K):
        def apply(i,t):
            x,y=G[i:i+2].copy()
            G[i]=math.cos(t)*x+math.sin(t)*y
            G[i+1]=math.cos(t)*y-math.sin(t)*x
        seq=stages(m,a,r)
        for i,t in seq:apply(i,t)
        J=G**2@J
        G=np.eye(N)
        for i,t in reversed(seq):apply(i,-t)
        out.append((G**2@J)[::2])
    bits=(np.arange(4**m)[:,None]>>np.arange(N))&1
    return np.array([bits@q.T for q in out])

def check_primary():
    """Independent code-path check against the experiment's compiled kernels."""
    from ip import Grid,Pulse,tables
    err=0.;num=0
    for d,b in [(3,1),(2,2)]:
        grid=Grid(d,b)
        m=d*b
        perm=np.array([(k%d)*b+k//d for k in range(m)])
        emit=(np.arange(1<<m)[:,None]>>perm)&1
        ids=np.arange(4**m)
        packed=sum(((ids>>(2*k+j))&1)<<(int(perm[k])+j*m) for k in range(m) for j in [0,1])
        for mode,phi in [('cz',np.pi),('cs',np.pi/2)]:
            F,G,_=marginals(m,.67,3,phi,.85,b)
            for tag,want in ((mode,F),('deph',G)):
                for k,T in tables(grid,Pulse(tag,.67,.85,3),[1,2,3]).items():
                    diff=abs(T[packed]@emit-want[k-1])
                    err=max(err,float(diff.max()))
                    num+=diff.size
    assert err<1e-11
    return dict(comparisons=num,worst=err)

def check():
    checks=check_primary()
    print('Compiled kernel comparisons',checks)
    m=6;K=3;a=.8
    vals=[]
    bit=np.arange(1<<m)
    chi=np.array([(-1)**int(y).bit_count() for y in bit])
    M=midpoint(m,a,K)
    for phi in (math.pi,math.pi/2):
        F,G,laws=marginals(m,a,K,phi)
        for k,(f,g,z,mid) in enumerate(zip(F,G,laws,M),1):
            mu=mobius(f)
            max_nonlin_deg=int(np.where(mu>1.e-9)[0][-1])
            assert max_nonlin_deg==[5,10,11][k-1]
            linear,quad=parity(m,f)
            assert abs(quad).max()<1e-12
            assert abs(linear).max()<1e-12 if k==1 else abs(linear).max()>1.e-6
            assert abs(parity(m,g)).max()<1e-12 and abs(parity(m,mid)).max()<1e-12
            assert mobius(g)[2:].max()<1e-10 and mobius(mid)[2:].max()<1e-10
            assert abs(z[:,0]-1).max()<1.e-12 and abs(z[:,1]+z[:,2]-2).max()<1.e-12
            h=z[:,1]-1
            c=np.mean(chi*h)
            assert abs(h).max()<=1+1.e-12
            assert np.mean(h*h)<=1+1.e-12
            assert abs(z[:,3]-1-.6*h).max()<1e-12
            assert np.max(abs(linear-h@((bit[:,None]>>np.arange(m))&1)/(1<<m)))<1.e-12
            tv=.5*np.mean(abs(z[:,3]-1-.6*chi))
            assert abs(tv-.3*(1-c))<1.e-12
            worst=int(abs(linear).argmax())
            record=dict(K=k,phi=phi,degree=max_nonlin_deg,max_per_degree=mu.tolist(),
                coefficient=float(mu[max_nonlin_deg]),parity_slope=linear.tolist(),
                max_abs_quadratic=float(abs(quad).max()),strongest_site=worst,
                strongest_slope=float(linear[worst]),parity_retained=float(c),
                tv_eta_point_six=float(tv),
                dephased_nonlinearity=float(mobius(g)[2:].max()),
                midpoint_nonlinearity=float(mobius(mid)[2:].max()))
            vals.append(record)
            print('phi %g K %d degree %d max coefficient %.9g strongest A%d slope %+.9g parity retained %.8g TV(eta=.6) %.8g'%
                  (phi,k,max_nonlin_deg,mu[max_nonlin_deg],worst,linear[worst],c,tv))
    return dict(primary=checks,m=m,bits=1,a=a,u=0.,observations=vals)

if __name__=='__main__':
    p=Path(__file__).with_suffix('.json')
    if '--read' in sys.argv:print(p.read_text())
    else:
        data=check()
        if '--save' in sys.argv:p.write_text(json.dumps(data,indent=2)+'\n')
        else:
            ref=json.loads(p.read_text())
            assert ref['primary']['comparisons']==data['primary']['comparisons']
            for row,old in zip(data['observations'],ref['observations'],strict=True):
                for key,y in row.items():
                    np.testing.assert_allclose(y,old[key],rtol=1.e-9,atol=1.e-10)
