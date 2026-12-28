"""Full self-dual binary escort: independent minimization, two gain flows, exact risks."""
from math import pi, sqrt, log, sin, cos
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq, minimize_scalar
from scipy.stats import binom


def root(t, beta):
    """Unique stationary positive root vector. Scalar bisection also suffices."""
    b = 2*beta
    a = 1-b
    if not (0 < beta < .5 and 0 <= t <= 1):
        raise ValueError('Require 0 < beta < 1/2 and 0 <= t <= 1.')
    if t in (0., .5, 1.):
        return np.sqrt([1.-t, t])
    def force(h):
        c, s = cos(h), sin(h)
        return a*(t*c-(1-t)*s)+b*(2*t-1)*s*c
    h = brentq(force, 0, pi/2, xtol=1.e-15, rtol=1.e-15)
    return np.array([cos(h), sin(h)])


def response(t, beta):
    return root(t, beta)[1]**2


def inverse(r, beta):
    b = 2*beta
    z = 1-b+b*r
    return r[1]*z[0]/(r[1]*z[0]+r[0]*z[1])


def action(r, f, beta):
    z = 1-2*beta*(1-r)
    return f @ (2*(z-1)**2 + 8*beta*z*(1-r))


def run_flow(t, beta, integral=False):
    f = np.array([1-t, t])
    b, a = 2*beta, 1-2*beta
    r0 = np.sqrt([.5,.5])
    star = root(t, beta)
    scale = star @ (f*(a+b*star))
    if integral:
        # The intensity state is not normalized during this transient.
        def rhs(_, v):
            r, loss = v[:2], v[2]
            return np.r_[f*(a+b*r)-loss*r, r@r-1]
        start = np.r_[r0, .25]
        time = 90/a
    else:
        # Evolve the constrained ODE via the angle to keep unit norm exactly.
        def rhs(_, v):
            c, s = cos(v[0]), sin(v[0])
            return [a*(t*c-(1-t)*s)+b*(2*t-1)*s*c]
        start = np.array([pi/4])
        time = 2*log(pi/(4e-8))/a
    sol = solve_ivp(rhs, [0, time], start, rtol=1.e-10, atol=1.e-12, method='DOP853')
    assert sol.success
    if integral:
        return max(abs(sol.y[:, -1]-np.r_[star,scale]))
    h = sol.y[0]
    r = np.array([np.cos(h), np.sin(h)])
    z = a+b*r
    act = f @ (2*(z-1)**2 + 8*beta*z*(1-r))
    assert np.max(np.diff(act)) < 1.e-10
    err = abs(r[1]**2-star[1]**2)
    assert np.all(err < pi/4*np.exp(-a*sol.t/2)+1.e-9)
    return float(err[-1])


def check():
    err = np.zeros(4)
    for beta in (.01,.1,.25,.4,.49):
        for t in np.linspace(0,1,201):
            r = root(t, beta)
            f = np.array([1-t,t])
            drive = f*(1.-2*beta+2*beta*r)
            lam = r @ drive
            q = r[1]**2
            err[0] = max(err[0], abs(inverse(r,beta)-t))
            err[1] = max(err[1], max(abs(drive-lam*r)))
            err[2] = max(err[2], abs(1-q-response(1-t,beta)))
            s = minimize_scalar(lambda h: action(np.array([cos(h),sin(h)]), f, beta),
                                bounds=(0,pi/2),method='bounded',options={'xatol':1.e-12})
            err[3] = max(err[3], abs(action(r,f,beta)-s.fun))
            fixed = t*t/(t*t+(1-t)**2)
            if 0 < t < .5:
                assert 0 < q < fixed < t
            elif .5 < t < 1.:
                assert t < fixed < q < 1.
    print('1005 roots. Max errors for inverse, stationarity, symmetry, independent action minimum')
    print(*[f'{e:.3e}' for e in err])
    assert max(err) < 1.e-10
    # Slow integral controller tested separately from the constrained one.
    for integral in (False, True):
        vals = [run_flow(t, b, integral) for b in (.1,.25,.4,.49)
                for t in (0.,.05,.33,.499,.5,.501,.8,1.)]
        print('32 flows', 'integral' if integral else 'constrained', 'max final error',
              f'{max(vals):.3e}')
        assert max(vals) < 2.e-8
    print('t       fixed      beta=.10    beta=.25    beta=.40    beta=.49')
    for t in (.01,.1,.3,.4,.49,.5,.51,.6,.7,.9,.99):
        fixed = t*t/(t*t+(1-t)**2)
        print(f'{t:4.2f}',*[f'{u:11.8f}' for u in [fixed]+[response(t,b) for b in (.1,.25,.4,.49)]])
    print('Exact mean H^2 for one binary split with half-count per label')
    print(' n      p         counts      fixed      beta=.10    beta=.25    beta=.40    beta=.49')
    for n in (16,128,1024):
        j = np.arange(n+1)
        t = (j+.5)/(n+1)
        table = np.vstack([t,t*t/(t*t+(1-t)**2)]+[
              [response(u,b) for u in t] for b in (.1,.25,.4,.49)])
        for p in (.1,.3,.49,.5):
            w = binom.pmf(j,n,p)
            assert abs(w.sum()-1) < 1.e-12
            h2 = .5*((np.sqrt(table)-sqrt(p))**2+(np.sqrt(1-table)-sqrt(1-p))**2)
            print(f'{n:4d}  {p:4.2f}',*[f'{u:11.8f}' for u in h2@w])


if __name__ == '__main__':
    check()
