"""Independent checks of the learning Hamiltonian and one coherent comparison."""
from pathlib import Path
from math import pi,sin
import numpy as np
import qasm,gain,engines,check

def run():
    d=gain.Data(np.array([3,1,0,2]))
    active=[(0,0,.14),(1,1,-.19)]
    for theta in (-.11,.11):
        prop=(0,0,theta)
        w=gain.ordered(active+[(0,0,pi/2+theta/2)])
        a=qasm.score_circuit(d,w)
        p,vec=check.simulate(list(qasm.emit(*a)))
        mu=p[0]-p[1]
        z=1.-2*((np.arange(len(vec))>>a[2][0])&1)
        def R(y):return y-2*vec*np.vdot(vec,y)
        def K(y):return -.5*(R(z*y)+z*R(y))
        err=np.linalg.norm(K(vec)-mu*vec)
        print('theta, score operator eigenvalue and residual',theta,mu,err)
        assert err<2.e-13
        for L in (8,16):
            code=np.arange(L)
            pmf=gain.distribution(mu,L)
            accept=sin(theta/2)*gain.decode(code,L)>0
            pa=pmf[accept].sum()
            ref=(1-pa)*engines.state(2,active)**2+pa*engines.state(2,gain.ordered(active+[prop]))**2
            lines=list(qasm.emit(*qasm.coherent_switch(d,active,prop,L)))
            observed,sv=check.simulate(lines)
            diff=np.max(abs(observed-ref))
            print('L, probability of applying pulse, max model probability error',L,pa,diff)
            assert diff<5.e-12
            if L==16 and theta<0:
                Path('coherent_step.qasm').write_text('\n'.join(lines)+'\n')
        for width in (4,8,16,1024):
            assert gain.decode(width//4,width)==gain.decode(3*width//4,width)==0.
    # Test the tensor-product Hamiltonian on a separate score and model.
    # Insert Y_0 before the noncommuting Z_0 Y_1 suffix.
    from scipy.linalg import expm
    Y=np.array([[0,-1j],[1j,0]]);Z=np.diag([1.,-1.])
    V=expm(.19j*np.kron(Y,Z))
    transported=V@np.kron(np.eye(2),Y)@V.conj().T
    psi=engines.state(2,active)
    probe=gain.ordered(active+[(0,0,pi/2)])
    a=qasm.score_circuit(d,probe)
    p,vec=check.simulate(list(qasm.emit(*a)))
    mu=p[0]-p[1]; B=d.scale*mu
    z=1.-2*((np.arange(len(vec))>>a[2][0])&1)
    # K(y) above uses the overwritten vec and z in this enclosing scope.
    def generator(matrix):
        return -1j*d.scale*np.column_stack([K(col) for col in matrix.T])@transported.T
    pre=np.outer(vec,psi)
    duration=.13
    term=pre.copy()
    evolution=pre.copy()
    for k in range(1,20):
        term=(duration/k)*generator(term)
        evolution+=term
    after=engines.state(2,gain.ordered(active+[(0,0,duration*B)]))
    residual=np.linalg.norm(evolution-np.outer(vec,after))
    t=gain.gamma_ratio(d.counts+.5)/gain.gamma_ratio(d.A)
    derivative=-(t@(vec.conj()@generator(pre))).real
    print('Frozen tensor Hamiltonian residual and risk derivative versus -B^2',residual,derivative,-B*B)
    assert residual<1.e-12 and abs(derivative+B*B)<1.e-12
    print('All score codes kept. The only measurements are the fresh model bits.')
if __name__=='__main__':run()
