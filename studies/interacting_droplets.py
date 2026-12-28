#!/usr/bin/env python3
"""Checks for 'Interacting Droplets and density estimation'. Only NumPy is needed.

Run: python3 interacting_droplets.py
All trials are classical simulations. Small masks are explicit so that exact
answers are available. The asymptotic separation is a proof about query access,
not an extrapolation of these simulations or a hardware timing.
"""
import itertools
import numpy as np

A, B = 4/5, 3/5
ROT = np.array([[A, -B], [B, A]])
C = 2*A*A*B*B


def switch(m, theta):
    m = np.asarray(m)
    return np.where(m > 0, C*(1-(A*A+B*B*np.exp(1j*theta))**np.maximum(m-1, 0)).real, 0.)


def bond_fit(counts, theta, dephased=False):
    counts = np.asarray(counts)
    p = counts/counts.sum(axis=-1, keepdims=True)
    m = counts + np.roll(counts, -1, axis=-1)
    s = C if dephased else switch(m, theta)
    flow = s*(np.roll(p, -1, axis=-1)-p)/2
    return p + flow - np.roll(flow, 1, axis=-1)


def check_bonds():
    err = 0.
    for m in range(1, 9):
        k = np.array([sum(x) for x in itertools.product((0,1), repeat=m)])
        R = np.array([[1.]])
        for _ in range(m):
            R = np.kron(R, ROT)
        for theta in (0., np.pi/3, np.pi, 5*np.pi/4):
            state = R.T @ (R[:,0]*np.exp(1j*theta*k*(k-1)/2))
            law = abs(state)**2
            err = max(err, abs(law.sum()-1), abs(law[:len(k)//2].sum()-1+switch(m, theta)))
    print('Bond: maximum state-vector / formula error', '%.3g'%err)
    assert err < 2e-13
    for theta in (0., np.pi):
        print('Bond: two observations, theta/pi =', theta/np.pi, 'switch = %.6f'%switch(2,theta))
    print('Bond: dephased switch = %.6f'%C)
    sample = np.array([2,0,0,0,0,0,0,0])
    print('Two observations in bin 0, predicted mass:', bond_fit(sample, np.pi))
    np.testing.assert_allclose(bond_fit(sample,np.pi)[[0,1,7]], [.668224,.165888,.165888])
    rng = np.random.default_rng(8464)
    print('Classical data: N, K, mean L1 change on dephasing, deterministic bound')
    for n,k in ((64,16),(512,32),(4096,64),(32768,128)):
        x = np.arange(k+1)/k
        probs = np.diff(x+.90*np.sin(2*np.pi*x)/(2*np.pi))
        cnt = rng.multinomial(n, probs, size=300)
        q = bond_fit(cnt,np.pi)
        gap = abs(q-bond_fit(cnt,np.pi,True)).sum(axis=1)
        bound = C*k/(n*(1-abs(A*A-B*B)))
        assert q.min() >= -1e-14 and gap.max() <= bound+1e-14
        np.testing.assert_allclose(q.sum(axis=1),1.,atol=2e-14)
        print('%6d %4d   %.8f  %.8f'%(n,k,gap.mean(),bound))


def hadamards(x):
    """Normalized Walsh transform on the final dimension."""
    y = np.array(x, dtype=float, copy=True, order='C')
    M = y.shape[-1]
    assert M & (M-1) == 0
    step = 1
    while step < M:
        pair = y.reshape(-1,2,step)
        left = pair[:,0,:].copy()
        pair[:,0,:] = left + pair[:,1,:]
        pair[:,1,:] = left - pair[:,1,:]
        step *= 2
    return y/np.sqrt(M)


def contact_signs(M):
    m = M.bit_length()-1
    assert m%2 == 0 and 2**m == M
    x = np.arange(M)
    return np.prod([1-2*(((x>>j)&1)*((x>>(j+1))&1)) for j in range(0,m,2)],axis=0)


def mix(x):
    return hadamards(hadamards(x)*contact_signs(x.shape[-1]))


def check_unitary():
    worst=0.
    for M in (4,16,64,256):
        U = mix(np.eye(M))
        x = np.arange(M)
        direct = contact_signs(M)[x[:,None]^x[None,:]]/np.sqrt(M)
        worst=max(worst, abs(U-direct).max(),abs(U@U.T-np.eye(M)).max())
    # One pair, F and G identical, with one negative phase on branch 11.
    F = np.array([1.,1.,1.,-1.])
    G = F.copy()
    print('Four paths: contact on/off contrasts', mix(F)@G/4, F@G/4)
    assert abs(mix(F)@G/4-.5)<1e-14
    rng = np.random.default_rng(2718)
    for M in (4,16,64,256):
        F,G = rng.choice([-1.,1.],(2,128,M))
        a = mix(F)
        s = np.mean(G*a,axis=1)
        # Both ancilla arms are retained.
        pplus = np.sum((a+G)**2,axis=1)/(4*M)
        pminus = np.sum((a-G)**2,axis=1)/(4*M)
        worst = max(worst, abs(pplus+pminus-1).max(),abs(pplus-pminus-s).max())
    assert worst < 2e-13
    print('Contact matrix, norm and two-arm readout maximum error %.3g'%worst)


def sign(r):
    return np.where(r>=0,1.,-1.)


def generate_masks(rng, M, rows):
    R = rng.normal(size=(rows,M))
    sigma = rng.choice([-1.,1.],size=rows)
    F = sign(R)
    G = sign(mix(R))*sigma[:,None]
    return sigma, F, G, np.mean(G*mix(F), axis=1)


def calibration():
    rng = np.random.default_rng(617)
    print('M, mean signed contrast (s.e.), theory, mean squared contrast, mean abs. off contrast')
    for M in (4,16,64,256,1024):
        batches = []
        for _ in range(32):
            sig,F,G,s = generate_masks(rng,M,128)
            batches.append(np.c_[sig*s,s*s,abs((G*F).mean(axis=1))])
        a = np.concatenate(batches)
        val = a[:,0].mean()
        se = a[:,0].std(ddof=1)/np.sqrt(len(a))
        theory = (2/np.pi)*np.sqrt(M)*np.arcsin(1/np.sqrt(M))
        assert abs(val-theory)<6*se
        print('%4d  %.6f (%.6f)  %.6f   %.6f   %.6f'%(M,val,se,theory,*a.mean(axis=0)[1:]))


def bit(rng, mean):
    return np.where(2*rng.random(np.shape(mean))-1 < mean,1.,-1.)


def shape(t):
    return 2*t*(1-t)


def droplet_filter(x):
    return (9*np.roll(x,1,axis=-1)+16*x+9*np.roll(x,-1,axis=-1))/34


def fit(z, b, t, A1, A2, J):
    """Fit using two independent +/-1 observations per training record."""
    r = np.bincount(np.floor(J*t).astype(int),weights=b*A1,minlength=J)*J/len(z)
    k = max(.25, np.mean(A1*A2))
    return np.clip(droplet_filter(r)/k,-.5,.5)


def classical_pair(rng, z, F, G, signs):
    """One unbiased two-entry estimate of s for each context in z."""
    M = len(signs)
    x,y=rng.integers(M,size=(2,len(z)))
    return np.sqrt(M)*signs[x^y]*F[z,x]*G[z,y]


def sample_fitted(rng, s, hhat, count):
    z = rng.integers(len(s),size=count)
    t = rng.random(count)
    a = bit(rng,s[z])
    b = bit(rng,a*hhat[(t*len(hhat)).astype(int)])
    return z,b,t


def density_test():
    rng = np.random.default_rng(9712041)
    M=256
    sig,F,G,s=generate_masks(rng,M,M)
    kappa=np.mean(s*s)
    assert kappa>.25
    print('Fixed calibration M=%d kappa %.6f E|s| %.6f'%(M,kappa,abs(s).mean()))
    print('N, J, quantum shape L1 (s.e.), fitted joint L1 (s.e.), uniform joint L1,')
    print('       4-entry classical shape L1 (s.e.), full-mask shape L1 (s.e.), cache at 4N entries (s.e.)')
    classic_rng=np.random.default_rng(42)
    signs=contact_signs(M)
    U=mix(np.eye(M))
    # With a known z, elementary classical score M U[y,x] F[x] G[y].
    for row in range(12):
        score=M*U*G[row,:,None]*F[row,None,:]
        assert abs(score.mean()-s[row])<1e-13
        assert abs((score**2).mean()-M)<1e-13
    for n,J in ((64,8),(512,16),(4096,32),(32768,64)):
        truth=shape((np.arange(J*256)+.5)/(J*256)).reshape(J,256)
        err=[]; sparse=[]; full=[]; cached=[]
        for _ in range(240):
            z=rng.integers(M,size=n)
            t=rng.random(n)
            b=bit(rng,s[z]*shape(t))
            a1=bit(rng,s[z])
            a2=bit(rng,s[z])
            hhat=fit(z,b,t,a1,a2,J)
            assert np.max(abs(hhat))<=.5
            err.append(abs(hhat[:,None]-truth).mean())
            c1=classical_pair(classic_rng,z,F,G,signs)
            c2=classical_pair(classic_rng,z,F,G,signs)
            shat=fit(z,b,t,c1,c2,J)
            raw=J*np.bincount((J*t).astype(int),weights=b*s[z],minlength=J)/n
            fhat=np.clip(droplet_filter(raw)/kappa,-.5,.5)
            sparse.append(abs(shat[:,None]-truth).mean())
            full.append(abs(fhat[:,None]-truth).mean())
            # Classical comparator at a budget of 4 n separate mask entries.
            # Spend this budget on the most frequent training contexts.
            num=min(M, (4*n)//(2*M))
            chosen=np.zeros(M,bool)
            chosen[np.argsort(-np.bincount(z,minlength=M),kind='stable')[:num]]=True
            values=s[z]*chosen[z]
            denom=np.sum(values**2)
            if num==M:
                chat=fhat
            elif denom>0:
                raw=J*np.bincount((J*t).astype(int),weights=b*values,minlength=J)/denom
                chat=np.clip(droplet_filter(raw),-.5,.5)
            else:
                chat=np.zeros(J)
            cached.append(abs(chat[:,None]-truth).mean())
        e=np.array(err)
        mu=np.array([e.mean(),e.std(ddof=1)/np.sqrt(len(e))])
        stats=lambda a:(np.mean(a),np.std(a,ddof=1)/np.sqrt(len(a)))
        print('%6d %3d  %.6f (%.6f)   %.6f (%.6f)   %.6f    %.6f (%.6f)   %.6f (%.6f)   %.6f (%.6f)'%
              (n,J,*mu,*(mu*abs(s).mean()),abs(s).mean()/3,*stats(sparse),*stats(full),*stats(cached)))
    z,b,t=sample_fitted(rng,s,hhat,200000)
    expected=np.mean(sig*s)*hhat.mean()
    empirical=np.mean(sig[z]*b)
    assert abs(expected-empirical)<6/np.sqrt(len(z))
    print('Output check, signed score predicted %.6f, sampled %.6f, retained %d/%d'%
          (expected,empirical,len(z),200000))
    # Explicit normalization after summing over the two mark values.
    delta=s[:,None]*hhat
    np.testing.assert_allclose((1+delta)/2+(1-delta)/2,1.,atol=1e-15)


if __name__=='__main__':
    check_bonds()
    check_unitary()
    calibration()
    density_test()
