"""One- and two-body model with matching first derivative of all one- and two-arm observables."""
from pathlib import Path
import numpy as np,triad as tr,truth,study as sc
from roots import Grid
def two_core(C,tau=.375,slices=1):
    C.compress()
    y=np.einsum('i,j,k->ijk',C.q[0],C.q[0],C.q[0])
    d=C.delta;r=(C.q@C.q[0])**2
    for i,h,t in tr.path(C.g.d,C.strength,tau,slices):
        j,k=[h[l] for l in range(3) if l!=i]
        p=C.p[h[i]];q=C.q[h[i]];u=C.q[j];v=C.q[k]
        X=np.moveaxis(y,i,0)
        z=((p+1j*q)@X.reshape(len(p),-1)).reshape(X.shape[1:])
        # Eigenvalue on state (x,z) is (x-d)(z-d) - (x-rj)(z-rk).
        a=np.expm1(-1j*t*(d*d-r[j]*r[k]))
        b=np.expm1(-1j*t*(d*d-r[j]*r[k]+r[k]-d))
        c=np.expm1(-1j*t*(d*d-r[j]*r[k]+r[j]-d))
        f=np.expm1(-1j*t*(d*d-r[j]*r[k]+r[j]+r[k]-2*d))
        left=u@z;right=z@v
        dz=a*z+(b-a)*np.outer(u,left)+(c-a)*np.outer(right,v)+(f-b-c+a)*(left@v)*np.outer(u,v)
        X+=p[:,None,None]*dz.real+q[:,None,None]*dz.imag
    assert abs(np.vdot(y,y)-1)<1.e-9
    return y
def two(C,tau=.375):return C.read(C.reduced(two_core(C,tau)).mean(0))
def job(t):
    i,k=t;case,d,bits=truth.CASES[i];g=Grid(d,bits)
    W=truth.continuous_weights(case,g)
    rows=sc.read('test_sample.json')[96*i+k:96*i+k+16];out=[]
    for r in rows:
        X=truth.data(case,g,r['n'],r['seed'])
        C=tr.learn(g,X)
        y=two_core(C);p=C.read(C.reduced(y).mean(0))
        v=C.core();q=C.read(C.reduced(v).mean(0))
        H=lambda p:truth.assess(p,W)['H']
        assert abs(H(q)-r['res']['three'])<1.e-9
        out.append(dict(case=case,n=r['n'],seed=r['seed'],res=dict(two=H(p),three=H(q)),
                state=float(np.linalg.norm(v-y)),distance=float(np.linalg.norm(np.sqrt(q)-np.sqrt(p))/np.sqrt(2))))
    return out
def report(rows):
    print('Two-body mean',np.mean([r['res']['two'] for r in rows]),'three minus two',sc.interval(rows,'three','two'))
    for k in ['state','distance']:
        z=[r[k] for r in rows]
        print(k,'mean median max',np.mean(z),np.median(z),max(z))
if __name__=='__main__':
    sc.run(job,[(i,k) for i in range(6) for k in range(0,96,16)],'compare.json',report)
