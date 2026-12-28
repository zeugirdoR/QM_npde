"""All-outcome coherent preparation with a smooth phase window.

The pair walk has conjugate phase fractions +/- theta with q=sin^2(pi theta).
The error after inverse estimation is equal by unitarity to the pre-inverse
error against the same phase state tensored with the ideal squeezed packet.
Small examples below also explicitly apply the inverse to all registers.
"""
import numpy as np
from clock import squeeze,metric,phat,f
from scipy.interpolate import CubicSpline

def compact_sq(deltas,order=48):
    """Squared L2 distance of the normalized compact roots. Integrate the
    radius analytically, split the angle at the ellipse-circle crossing.
    """
    t,w=np.polynomial.legendre.leggauss(order)
    d=np.abs(np.asarray(deltas))[:,None]
    cross=np.arctan(np.exp(d/2))
    val=0.
    for lo,hi in [(0.,cross),(cross,np.pi/2)]:
        th=lo+(hi-lo)*((1+t)/2)
        u=np.exp(d)*np.cos(th)**2+np.exp(-d)*np.sin(th)**2
        val=val+(hi-lo)[:,0]/np.pi*(((u-1)**2/(u*np.maximum(1,u)))@w)
    return val

grid=np.linspace(0.,.52,4097)
spline=CubicSpline(grid,compact_sq(grid))
assert abs(spline(grid[::20])-compact_sq(grid[::20],80)).max()<1.e-12
assert np.all(spline(grid)<=(grid**2)/2+1.e-12)

def window(M):
    return np.sqrt(2/(M+1))*np.sin(np.pi*(np.arange(M)+1)/(M+1))

def run(M,p,check=False):
    q=9/16-p/8
    theta=np.arcsin(np.sqrt(q))/np.pi
    k=np.arange(M)
    w=window(M)
    assert np.isclose(w@w,1.)
    amplitudes=np.fft.fft(w*np.exp(2j*np.pi*k*theta),norm='ortho')
    prob=abs(amplitudes)**2
    cost=np.sum(4*np.sin(np.pi*(k/M-theta))**2*prob)
    a=np.pi/(M+1)
    expected=2*(1-np.cos(a)-w[0]*w[-1]*np.cos(2*np.pi*M*theta))
    assert np.isclose(cost,expected,atol=2e-14)
    assert cost <= a*a*(1+4/(M+1))+1.e-14
    p_est=phat(k,M)
    rms=np.sqrt(np.sum(prob*(f(p_est)-f(p))**2))
    # In the 3-level truncation the squeeze on vacuum is a rotation
    # in levels 0 and 2 by sqrt(2)*log(g)/4, opposite on the two axes.
    da=np.sqrt(2)*np.log(metric(p_est)/metric(p))/4
    err=np.sqrt(np.sum(prob*2*np.sin(da)**2))
    # Norm error against a clean workspace AND the target state.
    if check:
        # Two invariant sectors for the two conjugate phases, not a selected one.
        delta=np.array([theta,-theta])
        phase=np.exp(2j*np.pi*delta[:,None]*k[None,:])
        init=(np.array([1.,1j])[:,None]*w[None,:])/np.sqrt(2)
        spec=np.fft.fft(init*phase,axis=1,norm='ortho')
        packets=np.array([squeeze(metric(x),3)[:,0] for x in p_est])
        joint=spec[:,:,None]*packets[None,:,:]
        restored=np.fft.ifft(joint,axis=1,norm='ortho')*phase.conj()[:,:,None]
        goal=init[:,:,None]*squeeze(metric(p),3)[None,None,:,0]
        assert np.isclose(np.linalg.norm(restored),1)
        assert abs(np.linalg.norm(restored-goal)-err)<1e-12
        # Undo window preparation and return the probability outside the
        # initial meter and pilot vector. No such branch is removed.
        back=np.einsum('ij,ijk->k',init.conj(),restored)
        residual=max(0.,1.-float(np.vdot(back,back).real))
        assert residual <= err**2+1e-12
        return rms,err,residual
    diff=abs(np.log(metric(p_est)/metric(p)))
    compact=np.sqrt(np.sum(prob*np.maximum(0.,spline(diff))))
    assert compact<=np.sqrt(np.sum(prob*diff**2/2))+1.e-10
    return rms,err,compact

if __name__=='__main__':
    print('M | forward + inverse single-pilot calls (general pair) | worst RMS density | worst truncated joint error | worst compact joint error')
    for M in (128,256,512,1024,2048,4096):
        r=np.array([run(M,p) for p in np.linspace(.25,.75,201)])
        print('%4d %6d %.9f %.9f %.9f'%(M,8*M-4,*r.max(axis=0)))
    for M in (128,512,2048):
        rms,err,res=run(M,.41,True)
        print('Explicit inverse, p=.41, M=%d, joint error %.9g, workspace residual probability %.9g'%(M,err,res))
