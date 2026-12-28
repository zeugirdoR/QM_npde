"""Independent two-register and rank checks. Run from this directory with python3 -B tp_verify.py."""
import numpy as np
from scipy.linalg import expm
import signed as s
import study
import twopop as tp


def generator(a):
    """Full real skew generators on the ordered A x B basis, not Gram updates."""
    r = a.r
    rr = np.kron(r, r)
    def skew(x, y):
        return np.outer(y, x) - np.outer(x, y)
    exchange = [skew(np.kron(r, u), np.kron(u, r)) for u in a.U]
    pair = [skew(rr, np.kron(u, u)) for u in a.U]
    return np.array(exchange), np.array(pair)


def marginal(state):
    return (state * state).sum(axis=1)


def spectrum(r, U, z, v, w, c):
    # Use the same thin basis on both sides. No D x D matrix is formed.
    R = np.linalg.qr(np.column_stack((r, v, w, U.T)), mode='r')
    x, y, f = R[:, :3].T
    A = R[:, 3:]
    core = np.outer(z*x+f, x) + np.outer(x, y) + (A*c) @ A.T
    return np.linalg.svd(core, compute_uv=False)


def audit():
    rng = np.random.default_rng(11235813)
    worst = {}
    def check(key, actual, expected, tol=2.e-11):
        delta = float(np.max(np.abs(actual-expected)))
        assert delta < tol, (key, delta, tol)
        worst[key] = max(worst.get(key, 0.), delta)

    trials = derivatives = simultaneous = 0
    for d, edges in [(3, 2), (4, 6), (6, 7), (8, 5), (9, 12)]:
        r = rng.uniform(.4, 1., d)
        r /= np.linalg.norm(r)
        U = rng.normal(size=(edges, d))
        U -= np.outer(U @ r, r)
        U /= np.linalg.norm(U, axis=1)[:, None]
        if edges > d:
            U[-1] = U[0]  # repeated axes and a singular Gram matrix
        assert abs(U[0] @ U[1]) > 1.e-5
        J = rng.uniform(.01, .8, edges)
        a = tp.Axis(r, U, J, 217)
        ex, pair = generator(a)
        assert np.linalg.norm(ex[0] @ ex[1] - ex[1] @ ex[0]) > 1.e-5
        # One mixed batch exercises both varied sweep counts and the packed
        # diagonal shortcut. B changes across jobs without changing the axes.
        params = [(ridge, t, gamma, L) for L in (1, 2, 4, 9)
                  for gamma in (0., .05, .5, 1., -1.)
                  for ridge, t in ((.01, 1.12), (8., -.43))]
        B = rng.uniform(.1, 1., (len(params), d))
        B[::3, 0] = 0.
        B /= np.linalg.norm(B, axis=1)[:, None]
        out = tp.run(a, B, params, details=True)
        P = np.outer(r, r)
        for b, (ridge, t, gamma, L), result in zip(B, params, zip(*out)):
            z, v, w, c, plus, pinched, minus = result
            weights = J/(J+ridge/a.m)
            state = np.kron(r, b)
            gates = [expm((t/L)*weight*(X+gamma*Y))
                     for weight, X, Y in zip(weights, ex, pair)]
            for _ in range(L):
                for gate in gates:
                    state = gate @ state
            M = state.reshape(d, d)
            ref = P @ M
            alt = M-ref
            check('norm', state @ state, 1.)
            check('joint amplitudes', np.outer(z*r+w, r)+np.outer(r, v)+(U.T*c) @ U, M)
            check('A marginal', plus, marginal(M))
            check('A sign reflection', minus, marginal(ref-alt))
            check('A pinching', pinched, marginal(ref)+marginal(alt))
            check('pinching = average', pinched, .5*(plus+minus))
            sv = np.linalg.svd(M, compute_uv=False)
            thin = spectrum(r, U, z, v, w, c)
            check('thin QR spectrum', np.pad(thin, (0, d-len(thin))), sv)
            trials += 1

        b = B[0]
        for ridge in (.01, 8.):
            weights = J/(J+ridge/a.m)
            K = (U.T*weights) @ U
            G = np.einsum('e,eij->ij', weights, ex)
            h = r @ b
            # Synthetic zero-sum density tangents of Fisher length sqrt(J).
            D = np.sqrt(J)[:, None]*r*U
            eps = 2.e-6
            def ignorance(q):
                return 4.*(1.-np.sqrt(q) @ b)
            g = -2.*np.sqrt(J)*(U @ b)
            grad_fd = (ignorance(r*r+eps*D)-ignorance(r*r-eps*D))/(2*eps)
            check('ignorance gradient (central)', grad_fd, g, 2.e-8)
            for gamma in (0., .05, .5, 1., -1.):
                vel = 2.*h*(1.+gamma)*r*(K @ b)
                slope = -h*(1.+gamma)*np.sum(g*g/(J+ridge/a.m))
                full = G + gamma*np.einsum('e,eij->ij', weights, pair)
                M0 = np.outer(r, b)
                dM = (full @ M0.ravel()).reshape(d, d)
                check('marginal slope (generator)', 2.*(M0*dM).sum(1), vel)
                check('ignorance slope (generator)', -(2.*b/r) @ vel, slope)
                for L in (1, 4):
                    rows = [(ridge, dt, gamma, L) for dt in (eps, -eps)]
                    qp, qd = tp.run(a, b, rows)
                    check('marginal slope (central)', (qp[0]-qp[1])/(2*eps), vel, 2.e-8)
                    check('pinched slope (central)', (qd[0]-qd[1])/(2*eps), 0., 2.e-8)
                    check('ignorance slope (central)',
                          (ignorance(qp[0])-ignorance(qp[1]))/(2*eps), slope, 2.e-8)
                    derivatives += 1
            for frac in (0., .15, .3, .5, 1.):
                duration = frac*np.pi/np.linalg.eigvalsh(K)[-1]
                M = (expm(duration*G) @ np.kron(r, b)).reshape(d, d)
                pred, x, y = tp.spectral(a, b, ridge, frac)
                check('simultaneous marginal', pred, marginal(M))
                dvec = (np.eye(d)-P) @ M @ r
                check('simultaneous x,y', np.array([x, y]), np.array([b @ dvec, dvec @ dvec]))
                assert np.sqrt(marginal(M)) @ b >= h-2.e-11
                simultaneous += 1
    print(f'Dense skew-exponential cases {trials}, central derivative pairs {derivatives}, '
          f'simultaneous generators {simultaneous}. Random seed 11235813.')
    print('Maximum absolute errors')
    for key, val in worst.items():
        print(f'  {key:32s} {val:.4e}')


def widths():
    row = next(r for r in study.read('development.json')[::6]
               if r['case'] == 'chain' and r['n'] == 65536)
    print('\nDevelopment rank illustration only. First split, empirical B, '
          'x=.93 ridge=.01 t=1 L=4, varying feature sites n.')
    print(row)
    print('Schmidt rank counts singular values > 1e-10. Effective rank = exp(entropy of squared singular values).')
    print('k999 and k999999 retain 99.9% and 99.9999% of squared norm. tail2 is weight past the first two.')
    print(' n    D   E  gamma rank effective k999 k999999       tail2       norm_err')
    for n in (4, 8, 12, 16, 20):
        g, _, _, folds = s.data(row, n=n)
        a = tp.axis(folds[0], .93)
        b = np.sqrt(folds[0].emp)
        for gamma in (0., .05, .5):
            result = tp.run(a, b, (.01, 1., gamma, 4), details=True)
            z, v, w, c = [x[0] for x in result[:4]]
            sv = spectrum(a.r, a.U, z, v, w, c)
            rank = int((sv > 1.e-10).sum())
            assert rank <= (len(a.U)+1 if gamma else 2)
            err = abs(sv @ sv-1.)
            assert err < 2.e-10
            p = sv**2 / (sv @ sv)
            p = p[p > 0.]
            eff = np.exp(-p @ np.log(p))
            k, k2 = np.searchsorted(np.cumsum(p), [.999, .999999])+1
            print(f'{n:2d} {g.M:4d} {len(a.U):3d} {gamma:6.2f} {rank:4d} {eff:9.5f}'
                  f' {k:4d} {k2:7d} {p[2:].sum():11.4e} {err:14.4e}')


if __name__ == '__main__':
    audit()
    widths()
