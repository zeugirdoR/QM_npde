"""Actual calibrated settings. Distinguish a unitary branch from a mixed estimator."""
from mh_rank import *
def cfg():
    base=Path(__file__).resolve().parent
    for where in [base,base.parent,base.parent/'mh']:
        if (where/'mh_policy.json').exists():
            return {str(k):v['net'] for k,v in json.loads((where/'mh_policy.json').read_text()).items()}
    raise FileNotFoundError('Place mh_policy.json alongside this file or in its parent directory.')

def sample(m,bits,n,a,tau,weights,cap=16,base=915018483):
    L=m;t=angles(m,bits,L,a)
    D=1<<m;mix=np.zeros(D);est=np.zeros(D);emp=np.zeros(D);approx32=np.zeros(D);second=np.zeros(D);shrunk=np.zeros(D)
    ranks=[];errors=[];ret=[]
    H=lambda p,q:float(np.linalg.norm(np.sqrt(p)-np.sqrt(q))/np.sqrt(2.))
    def compare(p,v,e,lam):
        z=(1-lam)*e+lam*p
        return [H(z,(1-lam)*e+lam*v),H(z,e),H(z,(1-lam)*e+lam/D)]
    details={k:[] for k in weights}
    for i in range(n):
        x,src=sample_label(m,bits,base+i)
        psi=launch(x,t);y=reverse(psi,t,tau)
        start=spectrum(psi,m);stop=spectrum(y,m)
        state=MPS(m,x,cap);state.evolution(t,tau);v=state.dense()
        errors.append(scores(v,y)['H']);ret.append(float(abs(y[x])**2))
        ranks.append([start['rank999'],stop['rank999'],start['entropy'],stop['entropy']])
        p,q=np.abs(y)**2,np.abs(v)**2
        e=np.zeros(D);e[x]=1.
        mix+=p/n;est+=q/n;emp+=e/n
        state=MPS(m,x,32);state.evolution(t,tau);approx32+=np.abs(state.dense())**2/n
        G=psi*basis(m)[1]
        for l in range(L-1,-1,-1):
            if l<L-1:G*=basis(m)[0][l%2]
            G=dense_rot(G,-t[l])
        q2=tau**2*G**2;q2[x]=0.;r=float(q2.sum())
        if r>1.:q2/=r
        else:q2[x]=1.-r
        second+=q2/n
        gain=math.cos(tau/2)**(2*m)
        shrunk+=(gain*e+(1-gain)/D)/n
        for k,lam in weights.items():details[k].append(compare(p,q,e,lam))
    metrics={k:dict(lam=lam,medians=np.median(details[k],axis=0).tolist(),
                    pooled=compare(mix,est,emp,lam),
                h32=compare(mix,approx32,emp,lam)[0],h_second=compare(mix,second,emp,lam)[0],
                h_shrink=compare(mix,shrunk,emp,lam)[0]) for k,lam in weights.items()}
    return dict(m=m,bits=bits,L=L,a=a,tau=tau,n=n,cap=cap,seed=base,source=src,metrics=metrics,
                ranks=np.median(ranks,axis=0).tolist(),ret=float(np.median(ret)),
                h_mps=float(np.median(errors)),h_pooled=H(mix,est),h_pooled_uniform=H(mix,np.full(D,1/D)))

def results():
    by={}
    for key,(a,tau,weight) in cfg().items():by.setdefault((a,tau),{})[key]=weight
    for a,tau in by:
        for m,bits,n in [(8,1,32),(8,2,32),(12,1,32),(12,2,32),(12,3,32),(18,1,5),(20,1,1)]:
            yield sample(m,bits,n,a,tau,by[(a,tau)])
def display(row):
    text='m=%2d b=%d n=%2d med-rank %5.1f %5.1f H_MPS %9.6f pooled H_MPS %9.6f pooled H_unif %9.6f'%(row['m'],row['bits'],row['n'],*row['ranks'][:2],row['h_mps'],row['h_pooled'],row['h_pooled_uniform'])
    for k,z in row['metrics'].items():
        text+=' | '+k+' pooled H_MPS H_emp H_unif '+' '.join('%.7f'%x for x in z['pooled'])+' H32 %.8g H_second %.8g H_shrink %.8g'%(z['h32'],z['h_second'],z['h_shrink'])
    print(text,flush=True)
if __name__=='__main__':
    path=Path(__file__).resolve().with_name('mh_active.json')
    if '--read' in sys.argv:
        for row in json.loads(path.read_text()):display(row)
        sys.exit()
    r=[]
    for row in results():
        r.append(row);display(row)
    if '--save' in sys.argv:path.write_text(json.dumps(r,indent=1))
    else:
        for x,y in zip(r,json.loads(path.read_text()),strict=True):
            assert abs(x['h_pooled']-y['h_pooled'])<1e-6
            assert x['metrics'].keys()==y['metrics'].keys()
            for policy,q in x['metrics'].items():
                ref=y['metrics'][policy]
                for metric in ('lam','pooled','medians','h32','h_second','h_shrink'):
                    np.testing.assert_allclose(q[metric],ref[metric],rtol=1.e-6,atol=1.e-7)
