"""End-to-end validation of sampled words, projected budgets, direct means and fitted QASM."""
from flow_study import *
from flow_gate import build,verify
def check():
    rng=np.random.default_rng(120314);delta=amp=mc=tv=local=budget=drift=0.;shots=0
    for m in (3,5,7):
        theta=rng.uniform(-1.2,1.2,(m,2));L=(m-1).bit_length()
        for lay in LAYOUTS:
            for key in KINDS:
                if lay=='butterfly' and key=='coh' and m>5:sampled=False
                else:sampled=True
                r=Rule(key,g=.41,d=.79,lam=1.7,layout=lay);ref=[];z=score(theta,r,0,0)
                for arm in [0,1]:
                    th=theta[:,::-1] if arm else theta
                    k={'coh':L,'bare':0,'deph':0,'gap':1}[key]
                    args=dict(theta=th.ravel().tolist(),phase=(r.lam*np.sin(th[:,0])**2).tolist(),layout=lay,g=r.g,d=r.d,L=k)
                    a=verify.logical(**args)
                    if m<=5:amp=max(amp,verify.err(a,verify.physical(build.circuit(**args))))
                    law=verify.law(a)
                    if key!='bare':
                        for t in range(k,L):law=verify.classical_step(law,m,r.g,t,lay)
                    ref.append(law)
                signs=1.-2.*((np.arange(4**m)[:,None]>>(1+2*np.arange(m)))&1)
                delta=max(delta,np.max(abs(z-np.mean(ref,axis=0)@signs)))
                if not sampled:continue
                N=120000;u,b=run(theta,r,N,33572+m,True);shots+=N
                assert abs(read_words(b)-u).max()<1.e-13
                local=max(local,np.max(abs(z-u)))
                for a,w in enumerate(b.reshape(2,N//2,m)):
                    p=np.bincount(w@(4**np.arange(m)),minlength=4**m)/(N//2)
                    tv=max(tv,verify.tv(verify.coarse(p,m),verify.coarse(ref[a],m)))
                    mc=max(mc,verify.err(p,ref[a]))
    for m in (3,4,7,13,31,127,4095):
        x=np.arctan(rng.normal(size=(m,2)))
        for lay in LAYOUTS:
            h=exact(x,Rule(layout=lay),history=True)
            drift=max(drift,np.max(abs(h.mean(1)-h[0].mean())))
            b=rng.uniform(.001,.999,50);k=rng.uniform(.05,8.,50)
            a=cap(h[-1],b,k)
            budget=max(budget,abs(a.mean(1)-b).max(),abs(a-cap(12.+h[-1],b,k)).max())
            idx=(a>0)&(a<1)
            for i in range(len(k)):
                vals=a[i]-k[i]*h[-1]
                if idx[i].any():
                    t=vals[idx[i]][0]
                    assert abs(np.clip(t+k[i]*h[-1],0,1)-a[i]).max()<1.e-10
    assert max(delta,amp,drift,budget)<1.e-10 and local<.02 and mc<.013 and tv<.04
    return dict(shot_count=shots,gate_error=amp,mean_error=delta,charge_drift=drift,budget_and_shift=budget,
                empirical_max_joint_bin_error=mc,empirical_max_B_TV=tv,empirical_max_Z_error=local)
def schedules(save):
    out=Path('connected');out.mkdir(exist_ok=True)
    log=[]
    for n in ds.SIZES:
        row=next(v for v in get() if v['case']=='chain' and v['n']==n)
        g,X,W=ds.data(row);sd=seed(row);src=source(g,X)
        for key in ['coh','deph','gap','bare','tree','zero']:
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
                assert code.count('cx ')==m+6*sum(len(i) for i,j in layers(m,r.layout)) and code.count('measure ')==2*m and reps==32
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
    if save:Path('flow_check.json').write_text(json.dumps(db,indent=2))
