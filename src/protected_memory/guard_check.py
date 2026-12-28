"""Independent physical and logical tests, fitted gate schedules, and output decoding."""
from guard_connected import *
from guard_gate import build,verify
from guard_cone import _dense
import hashlib
def check():
    rng=np.random.default_rng(658252);table=delta=mc=joint=gap=0.;terms=shots=0
    for L in [1,2,3,4,8]:
        x=rng.uniform(-1.52,1.52,(4,5,2));r=Rule('coh',beta=-.79,gamma=.68,L=L)
        z,law=run(x,r,0,full=True)
        delta=max(delta,float(abs(z-exact(x,r)).max()))
        for j,y in enumerate(x):
            state=verify.logical(y.ravel().tolist(),r.beta,r.gamma,L)
            order=np.array([verify.interleave(k) for k in range(32)])
            physical=(abs(np.asarray(state))**2)[2*order[:,None]+order[None,:]]
            table=max(table,float(abs(law[j]-physical).max()));terms+=1024
            delta=max(delta,float(abs(z[j]-_dense(y,r.beta,r.gamma,L)).max()))
        for key in ('coh','gaps','bare','deph'):
            rule=replace(r,method=key);s=16384
            u,v=run(x,rule,s,83724+L,raw=True);shots+=s*len(x)
            assert np.max(abs(read_words(v)-u))<1e-13
            mc=max(mc,float(abs(run(x,rule,0)-u).max()))
    for L in (2,3,4):
        # Independent enumeration of every mask on a three-mode circuit.
        theta=rng.uniform(-1.2,1.2,(3,2));beta=.71;gamma=-.86
        sig=np.array([[(-1)**(s>>j&1) for j in range(6)] for s in range(64)],float)
        q=sig[:,::2];p=sig[:,1::2]
        checks=np.stack([p,q,p*q],axis=1)
        v=np.zeros(64)
        for masks in product(range(8),repeat=L-1):
            amp=verify.logical(theta.ravel(),beta,gamma,L,list(masks)+[0])
            v+=abs(np.asarray(amp))**2/8**(L-1)
        pred=analytic(theta[None],Rule('gaps',beta=beta,gamma=gamma,L=L))[0]
        gap=max(gap,float(abs(np.einsum('i,ijk->jk',v,checks)-pred).max()))
        # Direct full-word probability, with the final matching and conserved P.
        s=np.sin(theta);pr=s.prod(1)
        pp=((1+p*pr)/2).prod(1)
        h=(s[:,0]+p*s[:,1])/(1+p*pr)
        i,j=matching(3,L-1)[0]
        post=pp*(1.+np.sin(gamma)*np.sin(beta)*np.cos(beta)**(2*L-1)*h[:,i]*h[:,j]*(q[:,i]+q[:,j]))/8
        joint=max(joint,float(abs(v-post).max()))
    assert max(table,delta,joint,gap)<1e-12 and mc<.045
    return dict(probability_entries=terms,table_error=table,mean_error=delta,gap_mean_error=gap,gap_joint_error=joint,sampled_words=shots,sample_max_error=mc)
def schedules(save):
    manifest=[];large=[];largest=0.
    for n in ds.SIZES:
        row=next(v for v in get() if v['case']=='chain' and v['n']==n)
        g,X,W=ds.data(row);sd=seed(row);src=source(g,X)
        for key in ['coh','gaps','bare','deph','deep']:
            r=fitted(n,key);x=angles(src,r)
            z,words=run(x,r,S,sd,raw=True)
            _,q=from_words(X,words,g.bits,key)
            assert abs(q-decode(src,r,z)).max()<1.e-12 and abs(H(q,W.mean(0))-row['res'][key])<1.e-10
            it=programs(X,g.bits,key,S,sd);rr=np.random.default_rng(sd)
            for count in range(2):
                j,reps,code=next(it)
                masks=rr.integers(0,32,size=r.L).tolist() if key in ('gaps','deph') else [0]*r.L
                if key=='gaps':masks[-1]=0
                cfg=dict(theta=x[j].ravel().tolist(),beta=r.beta if key!='bare' else 0.,gamma=r.gamma if key!='bare' else 0.,L=r.L,masks=masks)
                name='fitted_%s_%s_%s.qasm'%(key,n,count)
                file=Path('guard_gate')/name
                assert build.circuit(**cfg)==code
                if save:file.write_text(code)
                else:assert file.read_text()==code
                error=verify.err(verify.physical(code),verify.logical(**cfg))
                largest=max(largest,error)
                manifest.append(dict(file=name,packet=j,repetitions=reps,config=cfg,cx=code.count('cx ')))
        r=fitted(n,'depth2_coh');m=g.M-1
        v,w=chain(angles(src,r),r,S,sd,True);grid,q=from_chain(X,w,g.bits)
        ref=next(t for t in read('net') if t['seed']==row['seed'])
        assert abs(H(q,W.mean(0))-ref['res']['net'])<1e-10
        code=program(X,g.bits);file=Path('connected')/('connected_'+str(n)+'.qasm')
        if save:file.parent.mkdir(exist_ok=True);file.write_text(code)
        else:assert file.read_text()==code
        assert code.count('cx ')==m+r.L*(3*m-1) and code.count('measure ')==2*m
        large.append(dict(file=file.name,n=n,seed=row['seed'],cx=code.count('cx '),wires=2*m,reps=S,H=H(q,W.mean(0))))
    if save:
        Path('guard_gate/fitted.json').write_text(json.dumps(manifest,indent=1))
        Path('connected/inputs.json').write_text(json.dumps(large,indent=2))
    assert largest<1.e-12
    return dict(small=len(manifest),large=len(large),error=largest)
if __name__=='__main__':
    save='--save' in sys.argv
    db=dict(checks=check(),schedules=schedules(save));print(db)
    if save:Path('guard_check.json').write_text(json.dumps(db,indent=2))
