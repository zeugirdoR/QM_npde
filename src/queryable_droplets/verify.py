"""Train and query through serialized gates on a small reproducible problem."""
from pathlib import Path
import itertools,json,time
import numpy as np
import circuit,counter,droplet,lookup
from roots import Grid
from bench import cells

def make_data():
    rng=np.random.default_rng(1524);n=64
    a=rng.integers(2,size=(n,4))
    a[:,1]=a[:,0]^(rng.random(n)<.08)
    a[:,2]=a[:,0]^(rng.random(n)<.20)
    a[:,3]=a[:,:3].sum(1)%2
    return (a+rng.random((n,4)))/2

def demo(target=Path('demo')):
    target.mkdir(exist_ok=True)
    X=make_data();S=4096;allx=cells(Grid(4,1))
    np.save(target/'rows.npy',X)
    times={};models={}
    for kind in ('submit','digital','hist'):
        rng=np.random.default_rng(1742);jobs=[]
        def submit(code,shots):
            i=len(jobs)
            if kind=='submit':
                p=circuit.simulate(code)
                one=int(rng.binomial(shots,p));raw=[shots-one,one]
            else:
                prob=counter.simulate(code)
                assert prob.max()>1-1e-10 and shots==1
                raw=rng.multinomial(1,prob/prob.sum()).tolist()
            jobs.append((code,raw))
            return raw
        start=time.perf_counter_ns()
        model=droplet.fit(X,1,kind,shots=S,submit=submit)
        vals=model.pdf(allx)
        times[kind]=(time.perf_counter_ns()-start)*1e-6
        assert abs(vals.mean()-1)<1e-11
        models[kind]=model
        if kind!='hist':
            assert len(jobs)==model.resources['splits']
            assert sum(sum(a) for _,a in jobs)==len(jobs)*(S if kind=='submit' else 1)
            for i,(code,raw) in enumerate(jobs):
                (target/('%s_%03d.qasm'%(kind,i))).write_text(code)
            (target/(kind+'.json')).write_text(json.dumps(dict(
                raw=[r for code,r in jobs],rules=model.rules,resources=model.resources,
                factors=[t.tolist() for key,t in model.factors]),indent=1))
        print(kind,'rules',model.rules,'jobs',len(jobs),'all outcomes',sum(sum(a) for _,a in jobs))
    assert np.max(abs(models['digital'].pdf(allx)-models['hist'].pdf(allx)))<1e-12
    query=[1,1,1,1]
    for bits in itertools.product([0,1],repeat=4):
        program=lookup.export(models['submit'],bits,S)
        f,k=lookup.decode(lookup.interpret(program),4,S)
        expected=models['submit'].pdf((np.asarray([bits])+.5)/2)[0]
        assert f==expected
        if list(bits)==query:
            (target/'query.qasm').write_text(program)
            print('Query',bits,'numerators',k,'density',f)
    print('16/16 programmable basis queries equal the compact model.')
    print('End-to-end demo CPU milliseconds, serialized training and 16 host queries',times)

def checks():
    worst=0;num=0
    for w in [1,2,4,8]:
        for n in range(8):
            for z in itertools.product([0,1],repeat=n):
                p=circuit.simulate(circuit.export(z,w))
                worst=max(worst,abs(p-(sum(z)+w/2)/(n+w)));num+=1
    rng=np.random.default_rng(6548)
    for n in [17,32,251,1024,4096]:
        z=rng.integers(2,size=n)
        p=circuit.simulate(circuit.export(z,4))
        worst=max(worst,abs(p-(sum(z)+2)/(n+4)));num+=1
    assert worst<1e-10
    print('Verified collision programs',num,'max error',worst)
    X=make_data()
    for k in ('submit','digital'):
        try:droplet.fit(X,1,k,submit=lambda code,s:[0,0])
        except ValueError:pass
        else:raise AssertionError('Short count return accepted')
    for b in (1,2,3,4):
        B=1<<b;X1=rng.random((127,3))
        A=droplet.fit(X1,b,'hist');Z=droplet.fit(X1,b,'collision')
        pts=cells(Grid(3,b))
        assert np.max(abs(A.pdf(pts)-Z.pdf(pts)))<1e-10 and abs(Z.pdf(pts).mean()-1)<1e-10
    print('Malformed batches rejected and multibit fits normalized.')
if __name__=='__main__':
    counter.check();checks();demo()
