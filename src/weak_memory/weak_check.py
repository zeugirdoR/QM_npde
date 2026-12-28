"""Compare the native sampler, moments, derivative, gate amplitudes and fitted programs."""
from weak_study import *
from weak_gate import build,verify
def check():
    rng=np.random.default_rng(15677);delta=derivative=amp=mc=tv=local=0.;shots=0
    for m in (3,5):
        theta=rng.uniform(-1.2,1.2,(m,2));r=Rule(g=.41,d=.79,e=-.06)
        fd=(exact(theta,replace(r,e=1.e-5))-exact(theta,replace(r,e=-1.e-5)))/2.e-5
        slope=exact(theta,replace(r,e=1.),True)-exact(theta,replace(r,e=0.))
        derivative=max(derivative,np.max(abs(fd-slope)))
        for key in ('coh','gap','deph','bare'):
            r=replace(r,kind=key)
            ref=[];z=score(theta,r,0,0)
            for a in [0,1]:
                th=theta[:,::-1] if a else theta
                k={'coh':2,'bare':0,'deph':0,'gap':1}[key]
                arg=dict(theta=th.ravel().tolist(),g=r.g,d=r.d,e=r.e,L=k)
                v=verify.physical(build.circuit(**arg));amp=max(amp,verify.err(v,verify.logical(**arg)))
                law=verify.law(v)
                if key!='bare':
                    for t in range(k,2):law=verify.classical_step(law,m,r.g,r.e,t)
                ref.append(law)
            signs=1.-2.*((np.arange(4**m)[:,None]>>(1+2*np.arange(m)))&1)
            delta=max(delta,np.max(abs(z-np.mean(ref,axis=0)@signs)))
            N=200000;u,b=run(theta,r,N,33572+m,True);shots+=N
            assert abs(read_words(b)-u).max()<1.e-13
            local=max(local,np.max(abs(z-u)))
            for a,w in enumerate(b.reshape(2,N//2,m)):
                p=np.bincount(w@(4**np.arange(m)),minlength=4**m)/(N//2)
                tv=max(tv,verify.tv(p,ref[a]));mc=max(mc,verify.err(p,ref[a]))
    assert max(delta,amp)<2.e-12 and derivative<1.e-7 and local<.015 and mc<.01 and tv<.052
    return dict(shot_count=shots,gate_error=amp,mean_error=delta,slope_error=derivative,
                empirical_max_bin_error=mc,empirical_max_TV=tv,empirical_max_Z_error=local)
def schedules(save):
    out=Path('connected');out.mkdir(exist_ok=True)
    log=[]
    for n in ds.SIZES:
        row=next(v for v in get() if v['case']=='chain' and v['n']==n)
        g,X,W=ds.data(row);sd=seed(row);src=source(g,X)
        for key in ['coh','deph','gap','bare','conserved']:
            r=fitted(n,key);x=angles(src,r);z,words=run(x,r,S,sd,True)
            _,q=from_words(X,words,g.bits,key)
            assert abs(q-decode(src,r,z)).max()<1.e-12 and abs(H(q,W.mean(0))-row['res'][key])<1.e-10
            if key!='coh':continue
            for a,reps,code in programs(X,g.bits,key,S,sd):
                m=len(x);path=out/('chain_%s_arm%d.qasm'%(n,a))
                if save:path.write_text(code)
                else:
                    old=path.read_text()
                    if code!=old:
                        # Permit platform differences in the final printed digits of angles.
                        import re
                        pat=r'\(([-+.0-9eE]+)\)'
                        assert re.sub(pat,'()',code)==re.sub(pat,'()',old)
                        assert np.allclose(np.array(re.findall(pat,code),float),np.array(re.findall(pat,old),float),rtol=0.,atol=1.e-12)
                assert code.count('cx ')==m+6*(m-1) and code.count('measure ')==2*m and reps==32
                log.append(dict(file=path.name,n=n,seed=row['seed'],arm=a,cx=code.count('cx '),wires=2*m,shots=reps,
                                H_both_arms=H(q,W.mean(0)),rule=asdict(r)))
    assert len(log)==6
    if save:(out/'inputs.json').write_text(json.dumps(log,indent=2))
    else:
        for a,b in zip(log,json.loads((out/'inputs.json').read_text()),strict=True):
            assert abs(a.pop('H_both_arms')-b.pop('H_both_arms'))<1.e-10 and a==b
    return len(log)
if __name__=='__main__':
    save='--save' in sys.argv
    db=dict(checks=check(),schedules=schedules(save));print(db)
    if save:Path('weak_check.json').write_text(json.dumps(db,indent=2))
