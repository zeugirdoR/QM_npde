"""Analytic and gate checks for tangent restoration and the first nonlinear term."""
from pathlib import Path
import sys,json
import numpy as np
from scipy.linalg import helmert
import protected as e,overlap as o,echo_gates as gates,device
from roots import Grid

def modevector(g):
    return 1.-2.*((np.arange(g.M)//(g.M//g.B))&1)
def phasetest(g,t,phi):
    """Insert a diagnostic relative phase before the protected inverse."""
    D=g.M;K=D//2;v=np.zeros(D,complex);v[[0,K]]=[1,t];v/=np.linalg.norm(v)
    s=(1+t*modevector(g))/np.sqrt(D*(1+t*t))
    X=e.echo(np.outer(v,v),forward_only=True)
    # At first order each input |0,K> or |K,0> is scattered into distinct paths.
    X[1:,1:]*=np.exp(1j*phi)
    for p,angle,r in reversed(list(e.schedule(D))):
        X=e.step(X,p,-angle,(r[:,None]|r)&~np.eye(D,dtype=bool))
    shape=(g.B,)*g.d
    W=np.fft.fftn(X.reshape(shape*2),norm='ortho').reshape(D,D)
    d=gates.rg.router_vector(s)
    T=W-2*np.outer(W@d,d)
    return e.fold(g,T),s,T
def gate_witness(save=False):
    g=Grid(2,2);D=g.M;chi=modevector(g);rows=[]
    for tag,phi in [('echo',0.),('flip',np.pi),('quarter',np.pi/2)]:
        x=.1;q,s,T=phasetest(g,x,phi)
        code=gates.compile(g,s,literal=True,reflect=False,tag_phase=phi)
        file=Path('witness_'+tag+'.qasm')
        if save:file.write_text(code)
        assert file.read_text()==code
        p,w=device.simulate(code)
        assert max(w)<D*D and abs(p-abs(T.T.ravel())**2).max()<1.e-12
        d=np.bincount(gates.decode(g,np.arange(D**2)),weights=p,minlength=D)
        assert max(abs(d-q))<1e-12
        h=1.e-5
        slope=((phasetest(g,h,phi)[0]-phasetest(g,-h,phi)[0])@chi)/(4*h/(1+h*h))
        k=(2+np.sqrt(2))/8;pred=k+(1-k)*np.cos(phi)
        assert abs(pred-slope)<2.e-9
        row=dict(name=tag,phi=phi,slope=float(slope),predicted=float(pred),contrast=float(d@chi),positive=float(d[chi>0].sum()),q=d.tolist(),**gates.gatecounts(code))
        print(tag,'slope, contrast at 0.1, P(even)',slope,d@chi,d[chi>0].sum(),row['wires'],sum(row['counts'].values()))
        rows.append(row)
    if save:Path('witness.json').write_text(json.dumps(rows,indent=1))
    else:
        for k,y in zip(rows,json.loads(Path('witness.json').read_text())):assert np.allclose(k['q'],y['q'],rtol=0,atol=1.e-12)
def linear():
    errs=[]
    for g in (Grid(3,1),Grid(2,2),Grid(3,2)):
        D=g.M;A=helmert(D,full=False).T;eps=1.e-5
        for mode in ('AB','BA','weak','wide'):
            for ref in (False,True):
                def prob(x):
                    s=1/np.sqrt(D)+x
                    return e.fold(g,e.pos(g,s/np.linalg.norm(s),mode,reflect=ref))
                jac=np.column_stack([(prob(eps*w)-prob(-eps*w))*(1+eps**2)*np.sqrt(D)/(4*eps) for w in A.T])
                errs.append(np.linalg.norm(jac-A,ord=2))
    print(len(errs),'full tangent Jacobians. Max spectral error',max(errs));assert max(errs)<5.e-8
    for mode in ('AB','wide'):
        for ref in (False,True):
            g=Grid(2,2);D=g.M;chi=modevector(g);x=.25
            s=(1+x*chi)/np.sqrt(D*(1+x*x))
            assert max(abs(e.fold(g,e.pos(g,s,mode,reflect=ref))-s*s))<1e-12
def nonlinear():
    g=Grid(2,2);D=g.M;u=np.ones(D)/np.sqrt(D)
    # Two real, orthogonal characters with nonzero pair scattering.
    h=modevector(g)*(2-2*(np.arange(D)%2))/np.sqrt(2*D)
    w=np.fft.ifftn(h.reshape(4,4),norm='ortho').ravel()
    assert abs(w[0])<1.e-13 and abs(np.linalg.norm(w)-1)<1.e-12
    for mode in ('AB','wide'):
        Y=np.outer(w,w);K=e.echo(Y,mode)-Y;c=np.linalg.norm(K)**2
        assert c>.01
        for ref in (False,True):
            target=(1 if ref else -1)*c/np.sqrt(D)
            def check(t):
                s=(u+t*h)/np.sqrt(1+t*t);M=e.pos(g,s,mode,reflect=ref)
                q=e.fold(g,M)
                eta=abs(t)/np.sqrt(1+t*t)
                assert .5*abs(q-s*s).sum()<=2*eta**3+2*eta**4+1.e-12
                assert abs(np.sum(abs(M[:,1:])**2)-eta**4*(c-eta**2*np.linalg.norm(K@w.conj())**2))<1.e-12
                return h@(q-s*s)/t**3,np.sum(abs(M[:,1:])**2),np.sum(np.linalg.svd(M,compute_uv=False)**4)
            x=.0015;z=(check(x)[0]+check(-x)[0])/2
            a,r,p=check(.3)
            print(mode,'reflected',ref,'cubic predicted, observed',target,z,'residual, purity t=.3',r,p)
            assert abs(z-target)<5.e-6 and p<.999999
if __name__=='__main__':
    gate_witness('--save' in sys.argv);linear();nonlinear()
