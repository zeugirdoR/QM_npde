"""Probe how density-level errors differ from state-by-state compression errors."""
from mh_rank import *

def composition(m,bits,L,a,tau,n,base=915018483,cap=16):
    t=angles(m,bits,L,a)
    D=1<<m;mix=np.zeros(D);est=np.zeros(D);emp=np.zeros(D)
    ranks=[];errors=[];returns=[]
    for i in range(n):
        x,src=sample_label(m,bits,base+i)
        psi=launch(x,t)
        y=reverse(psi,t,tau)
        start=spectrum(psi,m);stop=spectrum(y,m)
        state=MPS(m,x,cap);state.evolution(t,tau);v=state.dense()
        errors.append(scores(v,y)['H']);returns.append(float(abs(y[x])**2))
        ranks.append([start['rank999'],stop['rank999'],start['entropy'],stop['entropy']])
        mix+=np.abs(y)**2;est+=np.abs(v)**2;emp[x]+=1
    mix/=n;est/=n;emp/=n
    ref=np.sqrt(mix)
    def h(y):return float(np.linalg.norm(np.sqrt(y)-ref)/np.sqrt(2))
    gain=float(math.cos(tau/2)**(2*m))
    stats=dict(h_mps=h(est),h_empirical=h(emp),h_uniform=h(np.full(D,1./D)),
               h_shrink=h(gain*emp+(1.-gain)/D),
               h_per_row_median=float(np.median(errors)),h_per_row_mean=float(np.mean(errors)),
               median_return=float(np.median(returns)),return_proxy=gain,
               median_ranks=np.median(ranks,axis=0).tolist(),
               min_ranks=np.min(ranks,axis=0).tolist(),max_ranks=np.max(ranks,axis=0).tolist())
    return dict(m=m,bits=bits,L=L,a=a,tau=tau,n=n,cap=cap,seed=base,source=src,**stats)
def display(s):
    print('%2d %d %2d %.3f %.3f %2d %2d %5.1f %5.1f %.6f %.6f %.6f %.6f %.6f'%(s['m'],s['bits'],s['L'],s['a'],s['tau'],s['n'],s['cap'],*s['median_ranks'][:2],s['h_per_row_median'],s['h_mps'],s['h_empirical'],s['h_uniform'],s['h_shrink']),flush=True)
def suite():
    for m,bits,L,n in [(12,1,12,32),(12,2,12,32),(12,3,12,32),(18,1,18,5),(18,1,36,5)]:
        for a,tau in [(.55,1.1),(.55,.12),(.18,.12)]:
            yield composition(m,bits,L,a,tau,n)
if __name__=='__main__':
    path=Path(__file__).resolve().with_name('mh_ensemble.json')
    print('m b L a tau n cap rank_in rank_out H_row_med H_pool H_emp H_uniform H_shrink')
    if '--read' in sys.argv:
        for s in json.loads(path.read_text()):display(s)
        sys.exit()
    rows=[]
    for s in suite():
        rows.append(s);display(s)
    if '--save' in sys.argv:path.write_text(json.dumps(rows,indent=1))
    else:
        for x,y in zip(rows,json.loads(path.read_text()),strict=True):
            assert abs(x['h_mps']-y['h_mps'])<1.e-6
