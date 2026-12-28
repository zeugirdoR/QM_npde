"""Checks of terminal laws, means, transfer, fixed budget and saved circuits."""
from tri_study import *
from tri import product as closure
from tri_gate import build,verify
def check():
    rng=np.random.default_rng(961733)
    tv=mc=mean_err=drift=proj=one=0.;shots=0
    for m in [3,5,7,8]:
        f=rng.uniform(-.32,.86,m);ph=rng.uniform(-1.4,1.4,m)
        for R in [1,2,3]:
            for k in SAMPLED:
                r=Rule(k,g=.31,R=R,width=m)
                a={'coh':R,'bare':0,'cut':1,'deph':0}[k]
                args=[f.tolist(),ph.tolist(),r.g,r.d,a]
                law=verify.law(verify.logical(*args))
                if k in ['cut','deph']:
                    for j in range(a,R):
                        for t in range((m-1).bit_length()):law=verify.classical_step(law,m,r.g,t)
                z=run(f,ph,r,0);mean_err=max(mean_err,np.max(abs(z-verify.means(law,m))))
                drift=max(drift,abs(z.sum()-f.sum()))
                if R==1 and k=='coh':one=max(one,np.max(abs(closure(f,ph,r)-z)))
                S0=100000;u,w=run(f,ph,r,S0,202713+R+m,True);shots+=S0
                assert np.max(abs(read_words(w)-u))<1e-12
                p=np.bincount(w@(1<<np.arange(m)),minlength=1<<m)/S0
                tv=max(tv,verify.tv(law,p));mc=max(mc,verify.err(law,p))
    for m in [7,15,79,98,4095]:
        f=rng.uniform(-.32,.86,m);p=rng.uniform(-1.4,1.4,m)
        r=Rule(width=15 if m<16 else 8,R=1)
        z=run(f,p,r,0)
        one=max(one,abs(z-closure(f,p,r)).max())
        r=replace(r,R=3);z=run(f,p,r,0)
        for j in range(0,m,r.width):
            e=slice(j,j+r.width)
            drift=max(drift,abs(z[e].sum()-f[e].sum()))
            assert np.max(abs(z[e]-run(f[e],p[e],r,0)))<1.e-10
        base=rng.uniform(.01,.99,20);gain=rng.uniform(.1,8.,20)
        a=cap(z,base,gain);proj=max(proj,abs(a.mean(1)-base).max(),abs(a-cap(z+4.,base,gain)).max())
    assert max(one,drift,mean_err,proj)<1.e-10 and tv<.04 and mc<.01
    return dict(shots=shots,empirical_TV=tv,empirical_max_bin=mc,exact_mean=mean_err,conservation=drift,budget=proj,one=one)
def fitted_programs(save):
    out=Path('fitted');out.mkdir(exist_ok=True)
    log=[]
    for n in ds.SIZES:
        row=next(v for v in get() if v['case']=='chain' and v['n']==n)
        g,X,W=ds.data(row);sd=seed(row);s=source(g,X)
        for key in ['coh','deph','cut','bare','all_coh','all_deph','all_cut']:
            r=fitted(n,key);f,p,k=inputs(s,r);z,words=run(f,p,r,S,sd,True)
            _,q=from_words(X,words,g.bits,key)
            assert abs(H(q,W.mean(0))-row['res'][key])<1.e-10
            if key!='coh':continue
            [(o,reps,code)]=list(programs(X,g.bits,key,S,sd))
            path=out/('chain_%s.qasm'%n)
            if save:path.write_text(code)
            else:
                import re
                old=path.read_text();pat=r'\(([-+.0-9eE]+)\)'
                assert re.sub(pat,'()',code)==re.sub(pat,'()',old)
                assert np.allclose(np.array(re.findall(pat,code),float),np.array(re.findall(pat,old),float),rtol=0.,atol=2.e-10)
            assert code.count('cx ')==6*28*r.R and code.count('measure ')==len(f)==15 and reps==S
            # Independently check the complete 15-site logical law against native means.
            law=verify.law(verify.logical(f.tolist(),p.tolist(),r.g,r.d,r.R))
            assert np.max(abs(run(f,p,r,0)-verify.means(law,15)))<1.e-10
            log.append(dict(file=path.name,n=n,seed=row['seed'],cx=code.count('cx '),shots=reps,
                            query_modes=s[3][k].tolist(),H=H(q,W.mean(0)),rule=asdict(r)))
    if save:(out/'inputs.json').write_text(json.dumps(log,indent=2))
    else:
        for a,b in zip(log,json.loads((out/'inputs.json').read_text()),strict=True):
            assert abs(a.pop('H')-b.pop('H'))<1.e-10 and a==b
    return len(log)
if __name__=='__main__':
    save='--save' in sys.argv;db=dict(checks=check(),programs=fitted_programs(save));print(db)
    if save:Path('tri_check.json').write_text(json.dumps(db,indent=2))
