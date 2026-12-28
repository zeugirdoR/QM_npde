"""Independent floating-point contraction of an exchange star and synthetic tests.

Usage: python network_scale.py > network_scale.txt
Run in a new Python process. The benchmark includes the Gram matrix, all
unitary-channel updates and the complete measured law, excluding data
generation, verification and diagnostics.
"""
import os
for name in ("OPENBLAS_NUM_THREADS","GOTO_NUM_THREADS","OMP_NUM_THREADS",
             "MKL_NUM_THREADS","BLIS_NUM_THREADS","VECLIB_MAXIMUM_THREADS"):
    os.environ[name] = "1"
import json, platform, sys, time
from pathlib import Path
import numpy as np

def contract(X, angles):
    """X has K unit real rows of length D. Return hub mass, coefficients, Gram."""
    K, D = X.shape
    G = X @ X.T
    C = np.empty((K, K), dtype=np.complex128)
    C[0,0] = 1
    for j, (c,s) in enumerate(zip(np.cos(angles), np.sin(angles),strict=True),1):
        A = C[:j,:j]
        v = (1j*c*s) * (A @ G[:j,j])
        C[:j,j] = v
        C[j,:j] = v.conj()
        C[j,j] = s*s
        A *= c*c
    # Imaginary terms cancel on the diagonal since X is real.
    q = np.einsum("ix,ix->x",X,C.real.copy() @ X)
    return q, C, G

def dephased(X,angles):
    p = X[0]**2
    for x,a in zip(X[1:],angles,strict=True):
        p = np.cos(a)**2*p + np.sin(a)**2*x**2
    return p

def literal(X,angles):
    """Small instances only. Keep all leaves, then trace them together."""
    psi = X[0].astype(np.complex128)
    for x in X[1:]:
        psi = psi[...,None] * x
    for j,a in enumerate(angles,1):
        psi = np.cos(a)*psi - 1j*np.sin(a)*psi.swapaxes(0,j)
    Y = psi.reshape(len(X[0]),-1)
    return Y @ Y.conj().T

def dense(X,angles):
    """Independent D x D evolution, using left and right outer products."""
    R = np.outer(X[0],X[0]).astype(np.complex128)
    for x,a in zip(X[1:],angles,strict=True):
        y = R @ x
        c, s = np.cos(a),np.sin(a)
        R = c*c*R + s*s*np.outer(x,x) + 1j*c*s*(np.outer(y,x)-np.outer(x,y.conj()))
    return R

def draw(rng,D,L):
    weights = rng.exponential(1.0,(L+1,D))
    return np.sqrt(weights/weights.sum(axis=1,keepdims=True))

def verify():
    rng = np.random.default_rng(261201709)
    errors = dict(hub=0., dense=0., law=0., sign_reversal=0., dephased=0.)
    instances = 0
    for D,L in ((2,3),(2,8),(4,4),(4,6),(8,3),(16,2),(64,1)):
        for case in range(5):
            X = draw(rng,D,L)
            a = rng.uniform(-1.3,1.3,L)
            if case==1:
                X[1:] = X[0]
            elif case==2:
                a[0] = np.pi/2
            elif case==3:
                a[-1] = 0
            q,C,G = contract(X,a)
            R = literal(X,a)
            for k,value in (("hub",X.T @ C @ X - R), ("dense",dense(X,a)-R),
                            ("law",q - R.diagonal()), ("sign_reversal",q-contract(X,-a)[0])):
                errors[k] = max(errors[k],float(np.max(abs(value))))
            if L<=4:
                signs = 1 - 2*((np.arange(2**L)[:,None] >> np.arange(L)) & 1)
                average = np.mean([literal(X,a*z).diagonal().real for z in signs],axis=0)
                errors['dephased'] = max(errors['dephased'],float(np.max(abs(average-dephased(X,a)))))
            instances += 1
    assert max(errors.values()) < 1e-12
    return dict(instances=instances,max_abs=errors)

def scale(D,L):
    seed = 261205613 + D*10000 + L
    X = draw(np.random.default_rng(seed),D,L)
    a = 0.15 * (-1.)**np.arange(L)
    trials = 9
    q,C,G = contract(X,a)
    times = []
    for _ in range(trials):
        start = time.perf_counter_ns()
        contract(X,a)
        times.append((time.perf_counter_ns()-start)/1.e6)
    B = np.linalg.cholesky(G)
    spectrum = np.linalg.eigvalsh(B.T @ C @ B)
    assert np.min(q)>0 and abs(q.sum()-1)<1.e-12
    assert np.min(spectrum)>1e-12 and abs(spectrum.sum()-1)<1.e-12
    z = dephased(X,a)
    return dict(D=D,L=L,seed=seed,root_count=L+1,logical_address_qubits=(L+1)*(D.bit_length()-1),
        median_ms=float(np.median(times)),times_ms=times,rank_at_1e_12=int(sum(spectrum>1e-12)),
        min_eigenvalue=float(spectrum[0]),entropy_bits=float(-spectrum @ np.log2(spectrum)),
        eff_rank_purity=float(1/(spectrum@spectrum)),trace_error=float(abs(q.sum()-1)),
        tv_dephased=float(abs(q-z).sum()/2),hellinger_dephased=float(np.linalg.norm(np.sqrt(q)-np.sqrt(z))/np.sqrt(2)),
        stored_X_G_C_bytes=X.nbytes+C.nbytes+G.nbytes)

if __name__=="__main__":
    checks = verify()
    print("Exact star contraction with independent synthetic positive roots. One BLAS thread.")
    print("Verification against the complete state vector",checks)
    print("D L address_qubits median_ms rank entropy_bits trace_error TV_dephased X_G_C_MiB")
    rows=[]
    for D,L in [(4096,l) for l in (4,8,16,32,64,128,256)]+[(d,32) for d in (128,256,512,1024,2048,8192,16384,32768,65536)]:
        r=scale(D,L)
        print(D,L,r["logical_address_qubits"],"%.6f"%r["median_ms"],r["rank_at_1e_12"],
              "%.6f"%r["entropy_bits"],"%.2e"%r["trace_error"],"%.6f"%r["tv_dephased"],
              "%.4f"%(r["stored_X_G_C_bytes"]/2**20))
        rows.append(r)
    result=dict(version=dict(python=sys.version,numpy=np.__version__,machine=platform.machine()),
                conditions="Independent square roots of normalized exponential weights. Angles alternate +0.15 and -0.15 rad. Nine single-thread calls after warmup. Timings cover input Gram matrix through all D probabilities. Storage includes real X, real Gram G and complex C, excluding temporary arrays.",
                checks=checks,rows=rows)
    Path("network_scale.json").write_text(json.dumps(result,indent=2)+"\n")
