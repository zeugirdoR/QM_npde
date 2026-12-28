"""Separate verification of serialized gates, signal, conservation and asymptotics."""
import json,sys
from pathlib import Path
import numpy as np
from scipy.linalg import expm
import study,trials,rotations as rot,train_spin as train,evaluate,spin_gate,strict_gate,truth
tv=lambda p,q:float(.5*np.sum(abs(p-q)))
def closed(R,n,a,b):
    l=R.lam;om=np.arccos(np.clip(np.cos(a)*np.cos(b)-l*np.sin(a)*np.sin(b),-1,1))
    return (1-l*l)*np.sin(a)**2*(np.sin(n*om)/np.sin(om))**2
def gate_checks():
    rng=np.random.default_rng(315966)
    errs=[];gerrs=[]
    for m,k in ((2,1),(3,1),(3,2),(4,2)):
        for p in (rng.dirichlet(np.ones(1<<m)),np.full(1<<m,2.**-m),np.eye(1<<m)[2]):
            R=rot.Spectrum(p,k)
            for n in (2,3):
                seq=rot.schedule(n,*rng.uniform(-1.5,1.5,2))
                for mode in ('none','all','mix','return'):
                    q=R.walk(seq) if mode=='none' else R.deph(seq,mode)
                    asm=spin_gate.compile_qasm(p,k,seq,mode)
                    errs.append(abs(spin_gate.qasm_law(asm)-q).max())
                    if mode=='none':
                        assert abs(q-rot.direct(p,k,seq)).max()<1e-12
            for t in (.12,2.4):
                Y=expm(-1j*t*R.rho)@R.X
                assert abs(R.phase(t)-(abs(Y)**2).T.ravel()).max()<1.e-12
                for mode,w in [('coherent',.5),('record',.5),('record',.909)]:
                    q=R.phase(t) if mode=='coherent' else R.strict_record(t,w)
                    text=strict_gate.compile_qasm(p,k,t,mode,w)
                    gerrs.append(abs(strict_gate.qasm_law(text)-q).max())
    print('serialized walk controls',len(errs),'max error',max(errs))
    print('serialized phase controls',len(gerrs),'max error',max(gerrs))
    assert max(errs+gerrs)<1e-12

def gates(save):
    examples={}
    def give(label,asm,q,k):
        name=label+'.qasm'
        if save:Path(name).write_text(asm)
        existing=Path(name).read_text()
        lib=strict_gate if label.startswith('strict') else spin_gate
        observed=lib.qasm_law(existing)
        err=float(abs(observed-q).max())
        assert err<1.e-12 and abs(lib.qasm_law(asm)-q).max()<1e-12
        event=np.flatnonzero((np.arange(len(q))%(1<<k))==(np.arange(len(q))>>k))
        info=lib.inventory(asm)
        examples[label]=dict(counts=info,law=q.tolist(),event=event.tolist(),rate=float(sum(q[event])),error=err)
        print(name,info['width'],info['cx_equiv'],round(float(q[event].sum()),10),err)
    p=np.array([.45,.05,.05,.45]);R=rot.Spectrum(p,1)
    for sign,nm in ((1,'plus'),(-1,'minus')):
        seq=rot.schedule(2,np.pi/4,sign*np.pi/4)
        for mode in ('none','return','all','mix'):
            give('contrast_'+nm+'_'+mode,spin_gate.compile_qasm(p,1,seq,mode),R.walk(seq) if mode=='none' else R.deph(seq,mode),1)
    for angle,nm in [(.12,'calibrated'),(np.pi/.6,'inverted')]:
        give('strict_'+nm,strict_gate.compile_qasm(p,1,angle),R.phase(angle),1)
    f=rot.fit(truth.data('curve',rot.many.Grid(2,2),96,642382),2)
    cfg=evaluate.config();seq=train.sequence(2,cfg['walk'])
    for mode in ('none','return','mix','all'):
        give('learned_'+mode,f.program(seq,mode),f.law(seq,mode),2)
    give('strict_learned',f.phase_program(.12),f.phase(.12),2)
    give('strict_single',f.phase_program(.12,'single'),f.phase(.12),2)
    give('strict_learned_record',f.phase_program(.12,'record'),f.spectrum().strict_record(.12),2)
    assert np.isclose(f.from_counts({'0011':3,0:5})[3],.375)
    assert np.allclose(f.query([[0.,0.],[.27,0.]],f.p),16*f.p[:2])
    return dict(programs=examples,contrast_input=p.tolist(),fit_input=f.p.tolist())

def depth():
    R=rot.Spectrum(trials.signlaw(2),2)
    dp=[];theta=.12;a=.075/np.sqrt(3);b=7*np.pi/16
    for n in range(1,257):
        seq=rot.schedule(n,a,b)
        x,h,dev=rot.sectors(R.lam,seq,True)
        peak=abs(closed(R,n,a,b)-(1-R.lam**2)*abs(h)**2).max()
        z=R.read(x,h)
        assert peak<1.e-11 and dev<1.e-11
        dp.append(dict(n=n,phase_tv=tv(R.p,R.phase(theta*n)),walk_tv=tv(R.p,z),
                  signed_tv=tv(z,R.walk(rot.schedule(n,a,-b))),outside=float(R.lam@((1-R.lam**2)*abs(h)**2)),err=float(peak)))
    print('Floquet maximum error',max(y['err'] for y in dp))
    for k in ('phase_tv','walk_tv','signed_tv','outside'):
        v=np.array([y[k] for y in dp]);print(k,v.min(),v.max(),np.argmin(v)+1,np.argmax(v)+1)
    approach=[]
    for n in (2,4,8,16,32,64,128):
        seq=rot.schedule(n,theta/n,np.pi/2)
        w=R.walk(seq);dr=R.deph(seq,'return');exact=R.phase(theta)
        v=dict(n=n,walk_error=tv(w,exact),return_error=tv(dr,exact),contrast=tv(w,dr))
        approach.append(v);print('converge',v)
    dims=[]
    for k in (2,4,6,8,10):
        d=2*k;n=1+k;mult=2**(k//2)
        p=trials.signlaw(k)
        r=rot.Spectrum(p,k);l=.8-.2/mult
        v=.4*(1.-np.cos(theta*l))
        cycle=3./256*.24*(.8**(n-1)-(.2/mult)**(n-1))
        walk=r.walk(train.sequence(d,evaluate.config()['walk']))
        assert abs(tv(p,r.phase(theta))-v)<1.e-11
        z=dict(d=d,n=n,strict=v,walk=tv(p,walk),cycle_signed=cycle)
        dims.append(z);print('dimensions',z)
    sample=rot.Spectrum(np.array([.43,.07,.13,.37]),1)
    for ang in [.1,.05,.025,.0125]:
        v=sample.walk(rot.schedule(3,ang,.72));sm=rot.small(sample.p,1,3,ang,.72)
        print('expansions',ang,tv(v,sm)/ang**3,tv(sample.phase(ang),sample.phase2(ang*ang))/ang**4)
    return dict(depth=dp,approach=approach,dims=dims)
if __name__=='__main__':
    save='--save' in sys.argv
    gate_checks();examples=gates(save);data=depth()
    if save:
        Path('spin_examples.json').write_text(json.dumps(examples,indent=2));Path('spin_depth.json').write_text(json.dumps(data))
    else:
        old=study.read('spin_examples.json')
        for k,row in examples['programs'].items():
            np.testing.assert_allclose(row['law'],old['programs'][k]['law'],atol=1.e-12,rtol=0)
        ref=study.read('spin_depth.json')
        for key in data:
            for a,b in zip(data[key],ref[key],strict=True):
                assert max(abs(v-b[k]) for k,v in a.items())<1.e-10
