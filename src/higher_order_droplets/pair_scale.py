"""Strong, data-independent pair-rotation stress test. No density data or hardware.

    python pair_scale.py --save > pair_scale.txt
    python pair_scale.py --read
    python pair_scale.py --verify

One CPU thread. Bit zero is the hub. The two real rotations use ordered pairs
(00,11) and (01,10), with site i first and the usual cos,-sin / sin,cos matrix.
"""
import os
for name in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS',
             'GOTO_NUM_THREADS','BLIS_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):
    os.environ[name]='1'
from pathlib import Path
from itertools import combinations,product
import sys,time,json,platform
import numpy as np

def parameters(N):
    """Prefix of a single iid input sequence, with hub fixed to zero."""
    seed=28561327
    alpha=np.r_[0.,np.random.default_rng(seed).uniform(0.,.06,N-1)]
    edges=[(i,j,.22*(1+.25*np.cos(i+j)),.31*(1+.2*np.sin(2*i-j)))
           for i,j in list(combinations(range(1,N),2))+[(0,j) for j in range(1,N)]]
    return alpha,edges

def initial(alpha):
    v=np.array([1.])
    for a in alpha:v=np.concatenate((np.cos(a)*v,np.sin(a)*v))
    return v

def rotate(x,y,a):
    c,s=np.cos(a),np.sin(a)
    tmp=c*x-s*y
    y*=c
    y+=s*x
    x[:]=tmp

def evolve(alpha,edges):
    v=initial(alpha)
    for i,j,a,b in edges:
        if i>j:i,j,b=j,i,-b
        z=v.reshape(-1,2,1<<(j-i-1),2,1<<i)
        rotate(z[:,0,:,0,:],z[:,1,:,1,:],a)
        rotate(z[:,1,:,0,:],z[:,0,:,1,:],b)
    return v

def literal(alpha,edges):
    """Reference via individual computational basis transitions."""
    n=len(alpha)
    v=np.array([np.prod([np.sin(a) if (x>>i)&1 else np.cos(a) for i,a in enumerate(alpha)])
                for x in range(1<<n)])
    for i,j,a,b in edges:
        w=np.zeros_like(v)
        for x,val in enumerate(v):
            u,vj=(x>>i)&1,(x>>j)&1
            t=(a if u==vj else b)
            w[x]+=np.cos(t)*val
            w[x^(1<<i)^(1<<j)]+=(-1 if u else 1)*np.sin(t)*val
        v=w
    return v

def bloch(v):
    u,w=v.reshape(-1,2).T
    return np.array([2*(u@w),u@u-w@w])
def dephase(alpha,edges):
    x,z=np.sin(2*alpha),np.cos(2*alpha)
    for i,j,a,b in edges:
        c,d=.5*(np.cos(2*a)+np.cos(2*b)),.5*(np.cos(2*a)-np.cos(2*b))
        z[i],z[j]=c*z[i]+d*z[j],d*z[i]+c*z[j]
        x[i]*=np.cos(a+b)
        x[j]*=np.cos(a-b)
    return np.array([x[0],z[0]])
def occupations(v):
    n=len(v).bit_length()-1
    k=np.zeros(len(v),np.int8)
    for i in range(n):k[1<<i:2<<i]=k[:1<<i]+1
    return np.bincount(k,weights=v*v,minlength=n+1)
def cut(v,sites):
    """Contiguous or alternate balanced partition, always including the hub."""
    n=len(v).bit_length()-1
    axes=[n-1-i for i in reversed(sites)]
    row=v.reshape((2,)*n).transpose(axes+[j for j in range(n) if j not in axes]).reshape(1<<len(sites),-1)
    U,s,_=np.linalg.svd(row,full_matrices=False)
    p=s*s;p/=p.sum()
    c=np.cumsum(p)
    nz=p[p>0.]
    # A best pure-state rank-chi projection here is only a diagnostic.
    # The trace distance of its hub can be small despite large whole-state error.
    def truncate(chi):
        keep=min(chi,len(p));q=U[:,:keep]*s[:keep]
        a=q.reshape(-1,2,keep);b=a[:,0,:];d=a[:,1,:]
        z=np.array([2*(b*d).sum(),(b*b-d*d).sum()])/c[keep-1]
        return dict(kept_weight=float(c[keep-1]),
                    hub_trace_distance=float(.5*np.linalg.norm(z-bloch(v))))
    return dict(sites=sites,capacity=len(s),rank_probability_above_1e_12=int(sum(p>1e-12)),
                entropy_bits=float(-nz@np.log2(nz)),effective_rank=float(1/(p@p)),
                chi_99=int(1+np.searchsorted(c,.99)),chi_999=int(1+np.searchsorted(c,.999)),
                chi_9999=int(1+np.searchsorted(c,.9999)),
                truncation={str(chi):truncate(chi) for chi in [1,4,16,32,64]})
def verify():
    rng=np.random.default_rng(970110)
    errs=dict(amplitude=0.,dephased=0.,norm=0.,parity=0.,number_when_a_zero=0.)
    for n in range(2,9):
        for rep in range(6):
            alpha=rng.uniform(-1.5,1.5,n)
            edges=[(*rng.choice(n,2,replace=False),*rng.uniform(-2.,2.,2)) for _ in range(6)]
            v=evolve(alpha,edges)
            base=occupations(initial(alpha))
            errs['amplitude']=max(errs['amplitude'],float(max(abs(v-literal(alpha,edges)))))
            errs['norm']=max(errs['norm'],float(abs(v@v-1)))
            errs['parity']=max(errs['parity'],float(abs(occupations(v)[::2].sum()-base[::2].sum())))
            stay=evolve(alpha,[(i,j,0.,b) for i,j,a,b in edges])
            errs['number_when_a_zero']=max(errs['number_when_a_zero'],float(max(abs(occupations(stay)-base))))
            if rep==0:
                z=np.mean([bloch(evolve(alpha,[(i,j,h*a,h*b) for h,(i,j,a,b) in zip(signs,edges)]))
                           for signs in product((-1,1),repeat=len(edges))],0)
                errs['dephased']=max(errs['dephased'],float(max(abs(z-dephase(alpha,edges)))))
    assert max(errs.values())<2e-12
    return dict(circuits=42,exhaustive_sign_averages=7,errors=errs)
def run(n):
    alpha,edges=parameters(n)
    v=evolve(alpha,edges);z=bloch(v)
    ts=[]
    for _ in range(5):
        t0=time.perf_counter_ns()
        v=evolve(alpha,edges);z=bloch(v)
        ts.append((time.perf_counter_ns()-t0)*1.e-6)
    p=occupations(v);prior=occupations(initial(alpha))
    assert abs(p.sum()-1)<1.e-12 and abs(p[::2].sum()-prior[::2].sum())<1.e-12
    low=cut(v,list(range(n//2)));alt=cut(v,list(range(0,2*(n//2),2)))
    z0=dephase(alpha,edges)
    return dict(N=n,edges=len(edges),amplitudes=len(v),median_ms=float(np.median(ts)),times_ms=ts,
                hub_xz=z.tolist(),dephased_xz=z0.tolist(),hub_trace_distance=float(.5*np.linalg.norm(z-z0)),
                initial_P_over_2=float(prior[3:].sum()),P_over_2=float(p[3:].sum()),P_over_3=float(p[4:].sum()),
                mean_K=float(np.arange(n+1)@p),probabilities_K=p.tolist(),contiguous=low,alternating=alt)
def report(data):
    print(data['conditions'])
    print('Independent checks',data['checks'])
    print('N edges ms P_initial(K>2) P_final(K>2) mean_K hub_x hub_z hub_TD_dephased')
    for r in data['rows']:
        print(r['N'],r['edges'],'%.5f'%r['median_ms'],'%.4g'%r['initial_P_over_2'],'%.7f'%r['P_over_2'],
              '%.5f'%r['mean_K'],*['%.6f'%x for x in r['hub_xz']],'%.6f'%r['hub_trace_distance'])
    for name in ['contiguous','alternating']:
        print(name,'cut. N capacity rank_p>1e-12 entropy_bits chi99 chi999 chi9999 weight_chi16 hub_TD_chi16')
        for r in data['rows']:
            c=r[name];a=c['truncation']['16']
            print(r['N'],c['capacity'],c['rank_probability_above_1e_12'],'%.6f'%c['entropy_bits'],
                  c['chi_99'],c['chi_999'],c['chi_9999'],'%.6f'%a['kept_weight'],'%.6f'%a['hub_trace_distance'])
if __name__=='__main__':
    file=Path('pair_scale.json')
    if '--read' in sys.argv:report(json.loads(file.read_text()));sys.exit()
    checks=verify()
    if '--verify' in sys.argv:print(checks);sys.exit()
    rows=[run(n) for n in [5,7,9,11,13,15,17,19,20]]
    data=dict(system=[platform.platform(),sys.version,np.__version__],
        conditions='One CPU thread. Real state initialization, all pair rotations and hub X,Z. Median of five timed runs after one warm-up. Graph generation, excitation and Schmidt diagnostics excluded. Synthetic strong pulses, no fitted densities.',
        checks=checks,rows=rows)
    report(data)
    if '--save' in sys.argv:file.write_text(json.dumps(data,indent=2)+'\n')
    else:
        for r,s in zip(rows,json.loads(file.read_text())['rows'],strict=True):
            np.testing.assert_allclose(r['probabilities_K'],s['probabilities_K'],atol=1.e-10,rtol=0.)
            np.testing.assert_allclose(r['hub_xz'],s['hub_xz'],atol=1.e-10,rtol=0.)
