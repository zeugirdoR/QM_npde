"""Calibrated order/phase witnesses and a complete, two-round finite-shot experiment."""
import sys,json,math,time
from pathlib import Path
import numpy as np
import dynamics as dy,adaptive as a,transfer,device,pairchip,bench,study
from roots import fwht

def witnesses(save):
    root=Path('demo');root.mkdir(exist_ok=True)
    records=[]
    for name,A in [('real',np.array([2,0],complex)),('imag',np.array([1+1j,1-1j])),('three',np.array([2,1.+2j,3j,-1.])),('four',np.arange(1,9)*1j+np.arange(8)[::-1])]:
        D=len(A);v=fwht(A)/np.sqrt(D)/np.linalg.norm(A)
        for rev in (False,True):
            L=3 if name=='four' else 1
            q,y,M=transfer.explicit(v,L,rev)
            ids=np.array([0,D-1]);digits=[]
            for j,theta in enumerate([None,0.,np.pi/2]):
                code=pairchip.compile_pair(A,'transfer',L,rev,False,ids if j else None,theta)
                tag='transfer_'+name+('_reverse' if rev else '')+('_discovery','_real','_imag')[j]
                f=root/(tag+'.qasm')
                if save:f.write_text(code)
                assert f.read_text()==code
                p,vec=device.simulate(f.read_text())
                expected=dy.phase_law(q,y,1.,ids,theta).ravel() if j else q
                if j:
                    ref=np.zeros_like(v);ref[ids]=np.exp(1j*theta)/np.sqrt(len(ids))
                    arm=np.outer(ref,v);target=np.vstack([M+arm,M-arm])/2
                else:target=M
                W=np.zeros_like(target)
                for i,z in vec.items():
                    h,l=divmod(i,len(p));W[l,h]=z
                e=float(max(abs(p-expected)))
                vs=np.max(abs(W-np.exp(1j*np.angle(np.vdot(target,W)))*target))
                assert e<1.e-10 and vs<1.e-10
                digits.append(dict(name=tag,err=e,vec_err=vs,prob=p.tolist(),**pairchip.gatecounts(code)))
            records.append(dict(A=np.c_[A.real,A.imag].tolist(),L=L,reverse=rev,ids=ids.tolist(),jobs=digits))
            print(name,'reverse',rev,'q',q.round(5),'max prob err',max(t['err'] for t in digits))
    print('transfer max gate error',max(j['err'] for r in records for j in r['jobs']))
    if save:(root/'transfer.json').write_text(json.dumps(records,indent=1))

def plan(A,n):
    D=len(A);S=D*np.vdot(A,A).real/n**2;tau=math.sqrt(2*np.log(D)/n)
    T,c,R=a.budget(S,tau,D,n)
    return S,tau,T,c,R
def controlled_fit(X,run,kind='transfer'):
    A=a.signed_summary(X);D=len(A)
    S,tau,T,c,R=plan(A,len(X))
    if T==0:return np.empty(0,int),np.empty(0,complex)
    def ask(steps,shots,size):
        v=np.asarray(run(steps,shots))
        if v.shape!=(size,) or v.sum()!=shots or min(v)<0 or not np.all(v==v.astype(int)):
            raise ValueError('Backend must include every shot and every address')
        return v
    ct=ask(pairchip.compile_pair(A,kind,1),T,D)
    ids=a.screen(ct,c)
    if not len(ids):return ids,np.empty(0,complex)
    z=np.zeros(len(ids),complex)
    for j in range(2):
        code=pairchip.compile_pair(A,kind,1,ids=ids,theta=j*np.pi/2)
        v=ask(code,R,2*D)
        z+=1j**j*np.sqrt(S*len(ids))*(v[ids]-v[ids+D])/R
    keep=abs(z)>=tau
    return ids[keep],z[keep]
def demo(save,kind='transfer'):
    import twobody
    def compress(v):
        return transfer.compressed(v,1) if kind=='transfer' else twobody.evolve(v,kind)
    prefix='' if kind=='transfer' else 'coupled_'

    rng=np.random.default_rng(821137)
    # Ten variables for the timing test. This example uses analytically simulated measurement records.
    seed=913499130
    X,P,true=study.data('five',seed);n=len(X);D=512
    A,z,S=bench.prep(X);_,tau,T,c,R=plan(A,n)
    q,y=compress(z/np.sqrt(S));y*=np.sqrt(S)
    ct=rng.multinomial(T,q/q.sum());ids=a.screen(ct,c)
    h=[ct]
    for j in range(2):
        w=dy.phase_law(q,y,S,ids,j*np.pi/2).ravel().clip(min=0.)
        h.append(rng.multinomial(R,w/w.sum()))
    def replay():
        it=iter(h);jobs=[]
        def backend(code,shots):jobs.append((code,shots));return next(it)
        result=controlled_fit(X,backend,kind)
        return result,jobs
    Q=rng.random((1024,10));clock=[[],[],[]]
    for k in range(13):
        for j in rng.permutation(3):
            t=time.perf_counter_ns()
            if j==2:fit,jobs=replay()
            else:
                A=a.signed_summary(X);_,tau,_,_,_=plan(A,len(X));z=fwht(A)/n
                if j==1:
                    z=compress(z/np.sqrt(S))[1]*np.sqrt(S)
                fit=a.direct(z,tau)
            pred=a.query(Q,*fit)
            dt=(time.perf_counter_ns()-t)/1.e6
            if k>=2:clock[j].append(dt)
            assert pred.shape==(1024,)
    fit,jobs=replay();gatecount=[]
    for (program,shots),name in zip(jobs,['discovery','real','imag']):
        path=Path(prefix+'five_'+name+'.qasm')
        if save:path.write_text(program)
        assert path.read_text()==program
        gatecount.append(dict(shots=shots,**pairchip.gatecounts(program)))
    print('median CPU ms, direct / compressed exact / QASM with instantaneous replies',np.median(clock,axis=1))
    print('jobs',gatecount,'recovered',fit[0],'true',true)
    print('total CX',sum(t['counts'].get('cx',0)*t['shots'] for t in gatecount),
          'CCX',sum(t['counts'].get('ccx',0)*t['shots'] for t in gatecount))
    record=dict(seed=seed,timing=clock,gates=gatecount,counts=[hh.tolist() for hh in h],screen=ids.tolist(),
         model=np.c_[fit[0],fit[1].real,fit[1].imag].tolist(),true=true.tolist())
    if save:Path(prefix+'timing.json').write_text(json.dumps(record,indent=1))
    else:
        prev=json.loads(Path(prefix+'timing.json').read_text())
        for key in ('gates','counts','screen','model'):assert prev[key]==record[key]
def small():
    rng=np.random.default_rng(912)
    rows=rng.integers(4,size=(1024,4));rows[:400,0]=-rows[:400,1:].sum(1)%4
    X=(rows+.5)/4
    def backend(code,t):
        prob,_=device.simulate(code)
        return rng.multinomial(t,prob/prob.sum())
    model=controlled_fit(X,backend)
    g=np.indices((4,)*4).reshape(4,-1).T
    law=a.query((g+.5)/4,*model)
    print('small full gate run',model,'normalization',law.mean())
    assert min(law)>=-1.e-11 and abs(law.mean()-1.)<1e-10
if __name__=='__main__':
    save='--save' in sys.argv;witnesses(save);small();demo(save);demo(save,'detune_turn')
