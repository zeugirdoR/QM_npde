"""Small multi-stage experiment on an independent elementary gate interpreter."""
from pathlib import Path
import json,itertools
import numpy as np
import gates,memory
from roots import Grid
from bench import cells
def rows():
    rng=np.random.default_rng(57104)
    x=rng.integers(2,size=(48,3))
    x[:,1]=x[:,0]^(rng.random(len(x))<.15)
    x[:,2]=x[:,1]^x[:,0]^(rng.random(len(x))<.10)
    return (x+rng.random(x.shape))*.5

def demo(folder=Path('demo')):
    folder.mkdir(exist_ok=True);K=5;S=4096
    x=rows();np.save(folder/'rows.npy',x)
    weights=np.array([i.bit_count() for i in range(1<<K)])
    rng=np.random.default_rng(73021);log=[]
    def submit(text,shots):
        ket=gates.simulate(text);pmf=np.bincount(weights,abs(ket)**2)
        p=pmf/pmf.sum();h=rng.multinomial(shots,p)
        (folder/f'split_{len(log):02}.qasm').write_text(text)
        log.append(dict(hist=h.tolist(),pmf=p.tolist(),entropy=gates.one_qubit_entropy(ket),
                        updates=text.count('ry(')//K,cx=text.count('cx ')))
        return h
    m=memory.fit(x,1,'submit',S,submit=submit)
    replay=iter(log)
    def resubmit(text,shots):
        r=next(replay)
        return r['hist']
    m2=memory.fit(x,1,'submit',S,submit=resubmit)
    assert next(replay,None) is None
    v=m.pdf(cells(Grid(3,1)))
    assert np.allclose(v,m2.pdf(cells(Grid(3,1)))) and abs(v.mean()-1)<1e-13
    assert len(log)==m.resources['splits'] and sum(sum(r['hist']) for r in log)==m.resources['shots']
    assert sum(r['updates'] for r in log)==m.resources['updates']
    assert all(r['cx']==K*(K-1)*r['updates'] for r in log)
    assert (np.array([r['entropy'] for r in log])>1e-9).all()
    report=dict(rules=m.rules,resources=m.resources,factors=[t.tolist() for _,t in m.factors],programs=log)
    (folder/'fit.json').write_text(json.dumps(report,indent=1))
    print('Program count',len(log),'shots',m.resources['shots'],'rules',m.rules)
    print('Entropy range (bits)',min(r['entropy'] for r in log),max(r['entropy'] for r in log))
    print('Density on eight cells',v,'integral',v.mean())
    try:memory.fit(x,1,'submit',S,submit=lambda code,s:np.zeros(K+1,dtype=int))
    except ValueError:pass
    else:raise AssertionError('Missing shots accepted')
    return report

def kernels():
    rng=np.random.default_rng(3612);mx=0;control=0;num=0
    for K in [2,4,5,6,8,12,34]:
        for B,C,n in [(2,1,64),(4,4,1024),(8,1,63),(16,16,7)]:
            a=rng.integers(C,size=n);y=rng.integers(B,size=n)
            q,v,drift=memory.pmfs(a,y,B,C,K)
            assert v.sum()==n*(B.bit_length()-1)
            for i,z in memory.streams(a,y,B).items():
                w=memory.prior(B,i);expected=abs(gates.symmetric(z,w,K))**2
                mx=max(mx,float(max(abs(expected-q[i]))));num+=1
            u,v,_=memory.pmfs(a,y,B,C,K,twist=0.)
            p=u@np.linspace(1.,0.,K+1);p[v==0]=.5
            control=max(control,float(abs(memory.table(p,B,C)-memory.sine(a,y,B,C)).max()))
    print('Occupied streams checked',num,'max PMF discrepancy',mx,'max no-twist table error',control)
    assert max(mx,control)<1.e-9
if __name__=='__main__':kernels();demo()
