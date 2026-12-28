"""Gate checks, copy degree, marginal rank and contrast as the cycle grows."""
import numpy as np, json, sys
from pathlib import Path
import cycle_gate as gate, hierarchy as hh, many, study, trials

def audit():
    out=[];errors=[]
    for k in (2,4,6,8,10):
        L=1+k; h=k//2;r=1<<k;N=1<<(k-h)
        row=dict(d=2*k,L=L,rank=N,required=2*h)
        for tag,v in [('fixed',.2),('local',.5/L)]:
            a=1-v; eta=2*np.sqrt(a*v)
            p=trials.signlaw(k,eta=eta)
            A,F,T,mu=hh.terms(p,k,L)
            c=np.sqrt(a*v)*(a-v)*(a**(L-1)-(v/N)**(L-1))
            err=abs(F+c*trials.chars(k).T.ravel()/(r*r)).max()*(r*r)
            sv=np.linalg.svd(F.reshape(r,r),compute_uv=False)
            assert err<2.e-11 and np.max(abs(sv[:N]*r*np.sqrt(N)-c))<1.e-11 and sv[N]<1.e-12
            var=a**(2*L-1)+v*(v/N)**(2*L-2)-mu**2
            assert np.isclose(T@T,var) and abs(F).sum()<=np.sqrt(var)+1.e-12 and var<=1/(2*L-1)
            assert np.max(abs(F+hh.terms(trials.signlaw(k,-1,eta),k,L)[1]))<1e-12
            row[tag]=float(abs(F).sum())
        print(row);out.append(row)
    for L in range(2,12):
        for z in (.012,.121,.222,.333,.391):
            p=np.diag([z,z,1-2*z,0.]).ravel();u=.25;sg=-1
            b,c=many.coeff(u,sg)
            ref=z+b*(z**2-z)+c*(z**L-z*(2*z**L+(1-2*z)**L))
            errors.append(abs(hh.law(p,2,L,u,sg)[0]-ref))
        assert c*(2+(-2)**L)!=0
    print('copy-degree diagonal check',max(errors))
    assert max(errors)<1.e-12
    return out

def circuits(save):
    errors=[];info={}
    rng=np.random.default_rng(15599)
    for L in (3,4,5):
        p=rng.dirichlet(np.full(4,.85))
        for mode in ['none','block','all']:
            for compact in [True,False]:
                for sg in [-1,1]:
                    t=.88
                    text=gate.compile_qasm(p,1,t,sg,mode,L,compact)
                    law=gate.qasm_law(text,L)
                    errors.append(abs(law-hh.law(p,1,L,np.sin(t)**2,sg,mode)).max())
    print('growing circuit checks',len(errors),'peak gate error',max(errors))
    assert max(errors)<1e-12
    # First examples show a five-copy contrast. The last uses a rank-three root.
    for name,L,p,k,u in [('five',4,trials.signlaw(1,h=1),1,(3+np.sqrt(3))/6),
                         ('rank3',3,np.diag([.15,.15,.70,0]).ravel(),2,.25)]:
        event=[0,3] if L==4 else [0]
        y=info[name]=dict(p=p.tolist(),event=event,L=L,u=float(u),k=k,programs={})
        for mode in (['none','block','all'] if L==4 else ['none']):
            for sg in ([-1,1] if L==4 else [-1]):
                file=name+('_minus_' if sg<0 else '_plus_')+mode+'.qasm'
                qasm=gate.compile_qasm(p,k,np.arcsin(np.sqrt(u)),sg,mode,L,True)
                if save:Path(file).write_text(qasm)
                assert Path(file).read_text()==qasm
                q=gate.qasm_law(qasm,L)
                exact=hh.law(p,k,L,u,sg,mode)
                err=float(abs(q-exact).max())
                assert err<1.e-12
                inv=gate.inventory(qasm)
                y['programs'][file]=dict(probabilities=q.tolist(),freq=float(q[event].sum()),max_error=err,gates=inv)
                print(file,inv['width'],inv['cx_equiv'],q[event].sum(),err)
                if mode=='none':
                    assert abs(q-hh.law(p,k,2,u,sg,mode)).max()>1.e-6
    return info
if __name__=='__main__':
    save='--save' in sys.argv
    out=dict(rank=audit(),examples=circuits(save))
    if save:Path('cycle_examples.json').write_text(json.dumps(out,indent=2))
    else:
        old=study.read('cycle_examples.json')
        for key in out['examples']:
            for name,r in out['examples'][key]['programs'].items():
                np.testing.assert_allclose(r['probabilities'],old['examples'][key]['programs'][name]['probabilities'],rtol=0,atol=1.e-12)
