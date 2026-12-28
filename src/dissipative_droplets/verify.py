"""Independent scalar minimization, gate checks, a small gate-by-gate fit and an interacting readout."""
from pathlib import Path
from itertools import product
from collections import Counter
import json,hashlib
import numpy as np
from scipy.stats import binom
from scipy.optimize import minimize_scalar
import pump,estimator,bench,gates
from roots import Grid
from network import boundary as chain

def scalar():
    p=np.linspace(0,1,10001)
    for m,alpha in ((1,0),(4,.25),(8,.25),(16,.25),(32,.25),(64,.25)):
        up,dn=pump.rates(p,m,alpha);q=up/(up+dn)
        assert min(up+dn)>.49999999 and max(up+dn)<1.00000001
        gap=abs(q-pump.response(p,m,alpha))
        assert max(gap)<=.5*min(.5,1/(m+2*alpha))**4+1.e-14
        print('m',m,'alpha',alpha,'max contraction',max(1-up-dn),'max stationary bias',max(abs(q-p)),'max four-cycle error',max(gap))
    err=[];err2=[]
    for p0 in (.001,.05,.1,.3,.5,.57,.68,.9,.998):
        k=np.arange(17);w=binom.pmf(k,16,p0)
        P=np.column_stack([16.25-k,k+.25])/16.5
        D=np.array([2*w@np.sum((np.sqrt(P)-e)**2,axis=1) for e in np.eye(2)])
        def action(q):
            r=np.sqrt([1-q,q])
            return D@r+2*np.sum((r-1)**2)
        fitted=minimize_scalar(action,method='bounded',bounds=(0,1),options={'xatol':2.e-14})
        q=pump.response(p0,steps=None)
        err.append(abs(fitted.x-q))
        err2.append(abs(fitted.fun-action(q)))
        path=pump.response(p0,steps=None)+(.5-q)*(1-sum(pump.rates(p0)))**np.arange(6)
        assert max(np.diff([action(v) for v in path]))<1.e-12
    assert max(err)<1e-7 and max(err2)<2.e-14
    print('independent minimization, max probability and action errors',max(err),max(err2))
    # The two population maps are generally noncommuting even though simulation is elementary.
    def matrix(p):
        u,d=pump.rates(p);return np.array([[1-u,d],[u,1-d]])
    a,b=matrix(.2),matrix(.8);nc=np.linalg.norm(a@b-b@a)
    assert nc>1.e-2
    print('commutator Frobenius norm, p=.2 and .8',nc)

def gates_test():
    rng=np.random.default_rng(7882112)
    ent=[];errors=[];avg=[]
    def observe(op,rho):
        if op.startswith('ccx'):ent.append(gates._negativity(rho,0))
    for m,alpha,T in ((1,0.,2),(2,.25,2),(16,.25,1)):
        tapes=np.array(list(product(range(m+1),repeat=2*T))).reshape(-1,T,2)
        pr=np.array([pump.simulate(pump.export(t,m,alpha),observe) for t in tapes])
        errors.extend(abs(pr-pump.schedule(tapes,m,alpha)))
        for p in (.03,.21,.52,.9):
            weights=binom.pmf(tapes,m,p).prod(axis=(1,2))
            assert abs(weights.sum()-1)<1.e-13
            avg.append(abs(pr@weights-pump.response(p,m,alpha,T)))
    for _ in range(256):
        tape=rng.integers(17,size=(4,2))
        errors.append(abs(pump.simulate(pump.export(tape),observe)-pump.schedule(tape)))
    assert max(errors)<1.e-12 and max(avg)<1.e-12 and max(ent)>1.e-3
    print('schedules',len(errors),'max serialized gate error',max(errors),'averaged error',max(avg),'peak M|flags negativity after CCX',max(ent))
    for bad in [[0,0],[0,2],[-1,2],[.5,.5]]:
        try:estimator.fit(np.array([[.1],[.8],[.2],[.4]]),1,kind='submit',submit=lambda *args:bad,shots=1)
        except ValueError:continue
        raise AssertionError('invalid counts accepted')

def demo():
    folder=Path('demo');folder.mkdir(exist_ok=True)
    rng=np.random.default_rng(78188);a=rng.integers(2,size=(48,3))
    a[:,1]=a[:,0]^(rng.random(48)<.1)
    a[:,2]=a[:,0]^a[:,1]^(rng.random(48)<.13)
    X=(a+rng.random(a.shape))*.5
    np.save(folder/'rows.npy',X)
    S=128;records=[];meter=np.random.default_rng(847844);digest=hashlib.sha256()
    def submit(text,shots):
        assert shots==1
        digest.update(text.encode())
        if len(records)%S==0:
            (folder/('split_%02d.qasm'%(len(records)//S))).write_text(text)
        prob=pump.simulate(text)
        bit=int(meter.random()<prob);records.append([prob,bit])
        return [1-bit,bit]
    model=estimator.fit(X,1,'submit',S,91736,submit)
    assert model.resources['shots']==len(records)
    assert model.resources['ones']==sum(r[1] for r in records)
    cells=bench.cells(Grid(3,1))
    assert abs(model.pdf(cells).mean()-1.)<1.e-13
    (folder/'fit.json').write_text(json.dumps(dict(seed_tapes=91736,seed_measure=847844,shots_per_split=S,resources=model.resources,
        qasm_sequence_sha256=digest.hexdigest(),factors=[(key,arr.tolist()) for key,arr in model.factors],all_probabilities_and_bits=records),indent=1))
    print('gate demo',model.rules,model.resources,'mass',model.pdf(cells).mean(),'QASM SHA256',digest.hexdigest())
    counts=Counter(x.split('(')[0].split()[0] for x in (folder/'split_00.qasm').read_text().splitlines()[4:])
    assert counts==dict(h=1,cx=17,reset=9,ry=16,ccx=4,measure=1)
    print('one-shot gate inventory',dict(counts))

def connected():
    # A raw bank of 49 observations, 18 ones, adds symmetric half counts.
    p=18.5/50;q=float(pump.response(p))
    A,_=chain.propagators(4);C=np.zeros_like(A)
    step,cov,pair=chain.dense_tools(4);rho=np.zeros((16,16),complex);rho[0,0]=1
    err=0
    for i in range(1,33):
        rho=step(rho,q);C=chain.evolve(A,C,q)
        err=max(err,np.max(abs(C-cov(rho))),max(abs(chain.sample(C,forced=j)[1]-rho[j,j]) for j in range(16)))
        if i==2:neg=chain.negativity(pair(rho))
    assert neg>0 and err<1.e-13
    print('coupled check, smoothed input',p,'pump q4',q,'negativity period 2',neg,'max covariance and full word probability error',err)
if __name__=='__main__':
    scalar();gates_test();demo();connected()
