#!/usr/bin/env python3
"""Conditional sensitivity of the Kingston Q2b comparison. No network calls.
Usage: python3 comparator.py ledger.json [--verify-module ../K48/adaptive_magnifier.py]
Redirect standard output to JSON. --verify-module is optional and requires SciPy.
Only the ideal comparator is redrawn. These are not hardware replications or new p-values.
"""
import argparse, hashlib, importlib.util, json, math, sys
from pathlib import Path
import numpy as np

N = 30_000
LABELS = ('none', '0-1', '1-2')
BITS = (np.arange(8)[:,None] >> np.arange(3)) & 1

def source_state(src):
    """Apply Ry(alpha_i+2 theta (-1)^b_j) at target i, conditional on control j."""
    a = np.broadcast_to(src['alpha'], (8,3)).copy()
    if src['edge'] != 'none':
        i, j = map(int, src['edge'].split('-'))
        a[:,i] += (2*src['theta'])*(1-2*BITS[:,j])
    z = np.prod(np.where(BITS, np.sin(a/2), np.cos(a/2)),axis=1)
    assert np.min(z)>0 and np.isclose(z@z,1.)
    return z

def fit(counts, psi):
    """Global positive-branch MLE of each graph, then the frozen BIC rule.
    Under an edge the free pair has three degrees of freedom. Its empirical joint
    table and the singleton empirical marginal maximize the likelihood separately.
    We explicitly verify that the angles realizing each optimum are in the frozen
    fit box, including for both *incorrect* edge models. Abort outside this domain.
    """
    c = np.ascontiguousarray(counts.T, dtype=float)
    assert c.shape[0]==8 and c.min()>0 and np.all(c.sum(0)==N)
    f = c/N
    u = np.stack([f[mask==1].sum(0) for mask in BITS.T])
    a = 2*np.arcsin(np.sqrt(u))
    amin,amax,tmax = a.min(),a.max(),0.
    m = [np.where(BITS[:,q,None],u[q],1-u[q]) for q in range(3)]
    p = m[0]*m[1]*m[2]
    def evaluate(p,k):
        assert p.min()>1.e-12 and np.max(np.abs(p.sum(0)-1))<2.e-13
        bic = -2*(c*np.log(p)).sum(0)+k*np.log(N)
        loss = np.maximum(0,1-(np.sqrt(p)*psi[:,None]).sum(0)**2)
        return bic,loss
    b0,l0 = evaluate(p,3)
    bics,losses = [b0],[l0]
    for i,j,other in [(0,1,2),(1,2,0)]:
        idx = BITS[:,i]+2*BITS[:,j]
        pair = np.stack([f[idx==t].sum(0) for t in range(4)])
        beta = 2*np.arctan2(np.sqrt(pair[1::2]),np.sqrt(pair[::2]))
        ai,th = (beta[0]+beta[1])/2, (beta[0]-beta[1])/4
        amin,amax,tmax = min(amin,ai.min()),max(amax,ai.max()),max(tmax,abs(th).max())
        b,l = evaluate(pair[idx]*m[other],4)
        bics.append(b)
        losses.append(l)
    assert amin>=0.15 and amax<=2.95 and tmax<=0.75
    bics,losses=np.array(bics),np.array(losses)
    win = bics.argmin(axis=0)
    return win, losses[win,np.arange(len(win))], (amin,amax,tmax,c.min()), bics, losses

def summary(x):
    return dict(mean=float(x.mean()),sd=float(x.std(ddof=1)),
                quantile_025_50_975=np.quantile(x,[.025,.5,.975]).tolist())

def probability(event):
    z=event.mean()
    return dict(fraction=float(z),mc_se=float(np.sqrt(z*(1-z)/len(event))))

def run(args):
    data = json.loads(args.ledger.read_text())
    diag=data['diagnostics']
    rows=diag['per_source']
    src=data['sources']
    assert len(src)==len(rows)==24 and data['backend']=='ibm_kingston'
    assert all(s['edge']==r['true_edge'] and r['index']==i for i,(s,r) in enumerate(zip(src,rows),1))
    states = np.array([source_state(s) for s in src])
    hardware = np.array([r['err_projected'] for r in rows])
    original = np.array([r['z30k_err_projected'] for r in rows])
    seed=data['comparator_seed']
    assert args.seed!=seed
    frozen = np.random.default_rng(seed)
    fresh = np.random.default_rng(args.seed)
    if args.verify_module:
        sys.dont_write_bytecode=True
        spec=importlib.util.spec_from_file_location('kingston_reference',args.verify_module)
        ref=importlib.util.module_from_spec(spec)
        sys.modules[spec.name]=ref
        spec.loader.exec_module(ref)
    by_src=[]
    counts=np.zeros(args.reps,dtype=int)
    means=np.zeros(args.reps)
    oracle_counts=counts.copy()
    oracle_means=means.copy()
    fixed=[]
    bounds=[]
    check=[]
    for idx,(s,z,h) in enumerate(zip(src,states,hardware)):
        graph=LABELS.index(s['edge'])
        c=frozen.multinomial(N,z*z)
        w,err,box,bs,ls=fit(c[None,:],z)
        fixed.append(err[0])
        assert w[0]==graph
        if args.verify_module:
            zref=ref.exact_statevector(ref.parse_edge_name(s['edge']),s['alpha'],s['theta'])
            assert np.max(np.abs(zref-z))<2e-15
            num=ref.fit_structure_from_counts(c,fit_visibility=False)
            assert num['edge_name']==LABELS[w[0]]
            check.append([max(abs(num['all_candidates'][k]['bic']-bs[j,0]) for j,k in enumerate(LABELS)),
                          abs(ref.state_squared_misfit(ref.exact_statevector(num['edge'],num['alpha'],num['theta']),z)-original[idx])])
        c=fresh.multinomial(N,z*z,size=args.reps)
        winner,loss,box,_,ls=fit(c,z)
        bounds.append(box)
        counts+=h<loss
        means+=loss/len(src)
        oracle_counts+=h<ls[graph]
        oracle_means+=ls[graph]/len(src)
        by_src.append(dict(index=idx+1,graph=s['edge'],hardware=float(h),frozen_mle=float(err[0]),
                           fresh_mean=float(loss.mean()),hardware_win_fraction=float((h<loss).mean()),
                           graph_errors=int((winner!=graph).sum())))
    fixed=np.asarray(fixed)
    assert np.array_equal(hardware<fixed, hardware<original)
    assert np.max(abs(fixed-original))<1.e-7
    bounds=np.asarray(bounds)
    def score(counts,means):
        return dict(wins=summary(counts),histogram_wins_0_to_24=np.bincount(counts,minlength=25).tolist(),
                    at_least_17=probability(counts>=17),at_least_18=probability(counts>=18),
                    comparator_mean=summary(means),hardware_lower_mean=probability(hardware.mean()<means),
                    hardware_lower_mean_and_17_or_more=probability((hardware.mean()<means)&(counts>=17)),
                    comparator_mean_below_frozen=probability(means<original.mean()))
    results=dict(scope='Only ideal 30k Z counts redrawn. Same 24 sources and hardware losses. Monte Carlo fractions are conditional sensitivities, not hardware replications or new p-values.',
                 ledger_sha256=hashlib.sha256(args.ledger.read_bytes()).hexdigest(),numpy=np.__version__,
                 fresh_seed=args.seed,suites=args.reps,shots_per_source=N,
                 hardware_mean=float(hardware.mean()),frozen=diag['paired_sign_test_vs_ideal_z30k'],
                 analytic_frozen=dict(mean=float(fixed.mean()),max_abs_per_source_loss_delta=float(np.max(abs(fixed-original))),
                                      wins=int((hardware<fixed).sum()),same_24_win_indicators=True,correct_graphs=24),
                 fresh_support=dict(min_cell_count=int(bounds[:,3].min()),min_alpha=float(bounds[:,0].min()),
                                    max_alpha=float(bounds[:,1].max()),max_abs_theta=float(bounds[:,2].max())),
                 fresh_bic=score(counts,means),fresh_oracle_graph=score(oracle_counts,oracle_means),
                 wrong_graphs_by_stratum={k:sum(r['graph_errors'] for r in by_src if r['graph']==k) for k in LABELS},
                 per_source=by_src)
    if check:
        results['numerical_crosscheck']=dict(module_sha256=hashlib.sha256(args.verify_module.read_bytes()).hexdigest(),
            max_abs_bic_difference_all_72=float(np.max(check,axis=0)[0]),same_24_selected_graphs=True,
            max_abs_numerical_vs_ledger_loss=float(np.max(check,axis=0)[1]))
    return results

if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('ledger',type=Path)
    ap.add_argument('--verify-module',type=Path)
    ap.add_argument('--reps',type=int,default=100000)
    ap.add_argument('--seed',type=int,default=2027010301)
    print(json.dumps(run(ap.parse_args()),indent=2))
