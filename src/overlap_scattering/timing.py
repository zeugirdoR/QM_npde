"""Classical controls and an OpenQASM controller with explicit all-shot decoding."""
from pathlib import Path
import time,json,sys
import numpy as np
from roots import fwht
import adaptive as a,overlap as o,study,bench,circuits,device,dynamics as dy
def params(A,n):
    D=len(A);S=float(D*np.vdot(A,A).real/n**2)
    tau=np.sqrt(2*np.log(D)/n)
    T,c,R=a.budget(S,tau,D,n)
    return S,tau,T,c,R
def fit(X,run,mode='AB'):
    A=a.signed_summary(X);S,tau,T,c,R=params(A,len(X));D=len(A)
    if T==0:return np.array([],int),np.array([],complex)
    def ask(code,n,d):
        ct=np.asarray(run(code,n))
        if len(ct)!=d or np.min(ct)<0 or ct.sum()!=n or not np.all(ct==np.floor(ct)):raise ValueError('include every address and shot')
        return ct
    ct=ask(circuits.compile(A,mode),T,D)
    ids=a.screen(ct,c)
    if not len(ids):return ids,np.array([],complex)
    z=np.zeros(len(ids),complex)
    for j in range(2):
        code=circuits.compile(A,mode,ids,j*np.pi/2)
        y=ask(code,R,2*D)
        z+=1j**j*(y[ids]-y[ids+D])*np.sqrt(S*len(ids))/R
    sel=abs(z)>=tau
    return ids[sel],z[sel]
def small():
    rng=np.random.default_rng(62035)
    x=rng.integers(4,size=(2048,4));x[:820,0]=(1-x[:820,1:].sum(1))%4
    X=(x+.5)/4
    def run(code,n):
        p,_=device.simulate(code);return rng.multinomial(n,p/p.sum())
    for mode in ['AB','wide']:
        model=fit(X,run,mode)
        cells=np.indices((4,)*4).reshape(4,-1).T
        y=a.query((cells+.5)/4,*model)
        print(mode,'gate run',model,'normalization',y.mean())
        assert min(y)>-1.e-12 and abs(y.mean()-1.)<1.e-11
def test(mode,save):
    seed=1046855110;X,P,true=study.data('five',seed)
    n=len(X);D=512;rng=np.random.default_rng(seed+420105)
    A,z,S=bench.prep(X);_,tau,T,c,R=params(A,n);q,g=o.run(z/np.sqrt(S),mode)
    ct=rng.multinomial(T,q/q.sum());ids=a.screen(ct,c)
    h=[ct];assert len(ids)>0
    for j in range(2):
        w=dy.phase_law(q,g,1,ids,j*np.pi/2).ravel().clip(min=0.)
        h.append(rng.multinomial(R,w/w.sum()))
    def replay():
        it=iter(h);jobs=[]
        def backend(code,n):jobs.append((code,n));return next(it)
        result=fit(X,backend,mode)
        return result,jobs
    Q=rng.random((1024,10));clock=[[],[],[]]
    for k in range(13):
        for j in rng.permutation(3):
            start=time.perf_counter_ns()
            if j==2:model,jobs=replay()
            else:
                A=a.signed_summary(X);S,tau,_,_,_=params(A,len(X));z=fwht(A)/n
                if j==1:z=o.run(z/np.sqrt(S),mode)[1]*np.sqrt(S)
                model=a.direct(z,tau)
            y=a.query(Q,*model);dt=(time.perf_counter_ns()-start)*1.e-6
            assert len(y)==1024
            if k>=2:clock[j].append(dt)
    model,jobs=replay();inventory=[]
    for (program,shots),name in zip(jobs,['discovery','real','imag']):
        path=Path('five_'+mode+'_'+name+'.qasm')
        if save:path.write_text(program)
        assert path.read_text()==program
        inventory.append(dict(shots=shots,**circuits.gatecounts(program)))
    print(mode,'direct / exact classical circuit rule / recorded QASM CPU ms',np.median(clock,axis=1),flush=True)
    print('inventory',inventory,'returned',model[0],'truth',true,flush=True)
    print('total gates',sum(sum(i['counts'].values())*i['shots'] for i in inventory),
          {k:sum(i['counts'].get(k,0)*i['shots'] for i in inventory) for k in ['cx','ccx','cu1']})
    record=dict(seed=seed,timing=clock,gates=inventory,counts=[hh.tolist() for hh in h],screen=ids.tolist(),
                model=np.c_[model[0],model[1].real,model[1].imag].tolist(),true=true.tolist())
    path=Path('timing_'+mode+'.json')
    if save:path.write_text(json.dumps(record,separators=(',',':')))
    else:
        prev=json.loads(path.read_text())
        for key in ('gates','counts','screen','model'):assert prev[key]==record[key]
if __name__=='__main__':
    small()
    for mode in ('AB','wide'):test(mode,'--save' in sys.argv)
