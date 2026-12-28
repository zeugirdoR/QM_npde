"""Full two-memory state, rank certificate and independent OpenQASM replay."""
import json,sys,numpy as np
from pathlib import Path
import overlap as o, device,circuits,general,dynamics as dy
from roots import Grid,fwht
def algebra():
    rng=np.random.default_rng(152386);err=[];trials=0
    for m in (3,4,5,6,7,8):
        D=1<<m
        for _ in range(12):
            v=rng.normal(size=D)+1j*rng.normal(size=D);v/=np.linalg.norm(v)
            seq=[(rng.choice(['A','B']),x) for x in rng.uniform(-np.pi,np.pi,size=rng.integers(1,26))]
            U,C,h=o.factors(v,seq)
            M=o.direct(v,seq);q,g=o.obs(M,v);r,z=o.compact(v,seq)
            err.extend([np.max(abs(M-U@C@U.T-np.diag(h))),max(abs(q-r)),max(abs(g-z))]);trials+=1
    assert max(err)<2.e-11
    print('random matrix and readout checks',trials,'max error',max(err))
    D=16;v=np.zeros(D,complex);v[[0,6]]=1/np.sqrt(2)
    M=o.direct(v,o.sequence('AB',4));B=o.direct(v,o.sequence('BA',4))
    ii=[0,1,15,2];jj=[6,7,5,8]
    block=M[np.ix_(ii,jj)]
    print('staggered disjoint minor magnitudes',abs(block),'det modulus',abs(np.linalg.det(block)))
    print('AB BA left TV',.5*abs(o.obs(M,v)[0]-o.obs(B,v)[0]).sum())
    assert abs(abs(np.linalg.det(block))-1/512)<1e-13
    for m in range(3,11):
        D=1<<m;H=D//2;v=np.zeros(D,complex);v[[0,H]]=1/np.sqrt(2)
        M=o.direct(v,o.sequence('wide',m))
        B=M[:H,H:];diag=abs(np.diag(B));lower=(np.cos(np.pi/8)-np.sin(np.pi/8))/(2*np.sqrt(H))
        assert np.max(abs(B-np.diag(np.diag(B))))<1e-12
        assert diag.min()>lower-1e-12 and np.linalg.matrix_rank(B)==H
        print('m',m,'rank',H,'smallest singular value',min(diag),'bound',lower)
def gates(save=False):
    folder=Path('demo');folder.mkdir(exist_ok=True)
    rng=np.random.default_rng(66001);records=[];errors=[]
    for key,mode,m in [('witness','AB',4),('witness','BA',4),('rank','wide',4),('random','AB',3),('random','repeat',3),('random','wide_rev',4),('general','AB',4),('general','wide',4)]:
        D=1<<m;g=None
        if key in ('witness','rank'):
            V=np.zeros(D,complex);V[[0,6 if key=='witness' else D//2]]=1
            A=fwht(V)
        elif key=='random':
            A=rng.integers(-4,5,size=D)+1j*rng.integers(-4,5,size=D)
        else:
            g=Grid(2,2);A=rng.integers(0,16,size=D).astype(float);A-=A.mean()
        v=(fwht(A) if g is None else general.spectrum(g,A))/np.sqrt(D)/np.linalg.norm(A)
        M=o.direct(v,o.sequence(mode,m));q,h=o.obs(M,v)
        ids=np.array([0,1,D-1]);jobs=[]
        for j,t in enumerate([None,0.,np.pi/2]):
            name=key+'_'+mode+['_address','_real','_imag'][j]
            file=folder/(name+'.qasm');ops=circuits.compile(A,mode,ids if j else None,t,g)
            if save:file.write_text(ops)
            assert ops==file.read_text()
            p,state=device.simulate(file.read_text())
            target=M
            if j:
                ref=np.zeros(D,complex);ref[ids]=np.exp(1j*t)/np.sqrt(len(ids))
                arm=np.outer(ref,v);target=np.vstack([M+arm,M-arm])/2
            actual=np.zeros_like(target)
            for k,x in state.items():
                b,i=divmod(k,len(p));assert b<D
                actual[i,b]=x
            vecerr=float(np.max(abs(actual-np.exp(1j*np.angle(np.vdot(target,actual)))*target)))
            law=dy.phase_law(q,h,1.,ids,t).ravel() if j else q
            err=float(max(abs(p-law)));errors.append(err)
            assert err<1.e-10 and vecerr<1.e-10
            jobs.append(dict(name=name,error=err,state_error=vecerr,prob=p.tolist(),**circuits.gatecounts(ops)))
        print(key,mode,'max error',max(j['error'] for j in jobs),'address wires',jobs[0]['wires'],flush=True)
        records.append(dict(key=key,mode=mode,A=np.c_[A.real,A.imag].tolist(),ref=ids.tolist(),jobs=jobs))
    if save:(folder/'records.json').write_text(json.dumps(records,indent=1))
    else:
        saved=json.loads((folder/'records.json').read_text())
        for x,y in zip(saved,records):
            for i,j in zip(x['jobs'],y['jobs']):assert np.allclose(i['prob'],j['prob'])
    print(len(errors),'QASM programs max probability error',max(errors))
if __name__=='__main__':algebra();gates('--save' in sys.argv)
