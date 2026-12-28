"""Cross-check the native sampler, phase projection, QASM schedules and scoring."""
from hyper_study import *
import hyper_sim as ref
from hyper_gate import build,verify
def verify_native():
    rng=np.random.default_rng(961238);err=emp=rawerr=0.;count=trials=0
    for graph in ['structured','random']:
        for phi,eta in [(.62,1.47),(.81,-.37),(pi/2,pi/2),(.82,0.)]:
            x=rng.uniform(-1.56,1.56,(3,3,4));G=matrix(phi,eta,graph)
            comp=run(x,G,0);test=np.zeros_like(comp)
            for mask in range(8):
                P=np.zeros((12,12))
                for a,b,t in edges(G,mask):P[a,b]=P[b,a]=t
                for i,j in product(range(3),repeat=2):
                    if i!=j:
                        for l,q in enumerate(x):
                            test[l,i,j]+=-(-1)**mask.bit_count()*ref.exact_cp(q.ravel(),P,[4*i,4*i+2,4*j+1,4*j+3],np.arange(0,12,4))/8;count+=1
            err=max(err,float(abs(test-comp).max()))
            for deph in [0,1,2]:
                s=65536
                obs,words=run(x,G,s,rng.integers(1,2**60),deph,True)
                trials+=len(x)*s
                rawerr=max(rawerr,float(abs(parity(words)-obs).max()))
                emp=max(emp,float(abs(obs-(test if not deph else 0)).max()))
    assert rawerr<1e-14 and err<1e-13 and emp<6/np.sqrt(s)
    return dict(moment_error=err,terms=count,max_empirical_error=emp,shots=trials,decoder_error=rawerr)
def verify_fits(save):
    manifest=[];gp=HERE/'hyper_gate';largest=0.
    for n in ds.SIZES:
        row=next(v for v in records('test') if v['n']==n and v['case']=='chain')
        g,X,W=ds.data(row);src=source(g,X)
        for key in ['coh','deph','random','hub']:
            r=fitted(n,key);G=matrix(r.phi,r.eta,r.graph);x=angles(src,r)
            deph={'coh':0,'deph':1,'random':0,'hub':2}[key]
            z,words=run(x,G,S,seed(row),deph,True)
            _,q=from_words(X,words,g.bits,key)
            assert abs(q-decode(src,r,z.sum(-1)/2)).max()<1e-13
            assert abs(H(q,W.mean(0))-next(t['res'][key] for t in get() if t['seed']==row['seed']))<1.e-10
            gen=programs(X,g.bits,key,S,seed(row))
            if key!='coh' and n!=4096:continue
            for t in range(8 if key=='coh' else 1):
                j,tag,reps,code=next(gen)
                assert j==0 and tag==t and code.count('cx ')==54
                name='fit_%s_%d_%d.qasm'%(key,n,t)
                msk=sum(1<<i for i in range(12) if ('\nz q[%d];'%i) in code)
                cfg=dict(theta=x[0].ravel().tolist(),k=4,edges=edges(G,t),mask=msk)
                assert code==build.circuit(**cfg)
                if save:(gp/name).write_text(code)
                else:assert code==(gp/name).read_text()
                v=np.asarray(verify.physical(code));y=np.asarray(verify.logical(**cfg))
                largest=max(largest,float(abs(v-y).max()))
                manifest.append(dict(file=name,n=n,key=key,sign_code=t,repetitions=reps,config=cfg))
    assert largest<1.e-12
    if save:(gp/'fitted.json').write_text(json.dumps(manifest,indent=1))
    return dict(programs=len(manifest),max_amplitude_error=largest)
if __name__=='__main__':
    save='--save' in sys.argv
    db=dict(native=verify_native(),fits=verify_fits(save));print(db)
    if save:Path('hyper_check.json').write_text(json.dumps(db,indent=2))
