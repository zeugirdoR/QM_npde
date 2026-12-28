from pathlib import Path
import hashlib,json
from collections import Counter
import numpy as np
from scipy.optimize import minimize_scalar
import phase,device,estimator,bench
from roots import Grid

def check():
    F=phase.kernel();errs=[];deph=[];probs=[];purities=[];opt=[]
    for k in range(17):
        for l in range(17):
            n=[1,5,16,39,124,501][(17*k+l)%6]
            text=phase.export(k,l,n)
            q,b,pur=device.simulate(text,detail=True)
            errs.append(abs(q-phase.single(k,l,n)))
            deph.append(abs(.5*(q+device.simulate(text,flip=True))-phase.single(k,l,n,'dephase')))
            probs.append(abs(b-(1+F[k,l])/2))
            purities.append(pur)
            a,r=phase.T[k],phase.T[l]
            # Equal-weight Hellinger centroid of P and its geodesic reference.
            s=(1-phase.gains(n))*a+phase.gains(n)*r
            def loss(x):return 1.-.5*(np.cos(a-x)+np.cos(s-x))
            z=minimize_scalar(loss,method='bounded',bounds=(0,np.pi/2),options={'xatol':1.e-11})
            opt.append(abs(loss((a+s)/2)-z.fun))
    print('289 schedules. Max errors in readout, dephased, swap, midpoint loss:',max(errs),max(deph),max(probs),max(opt))
    print('Minimum swap-control purity before X readout',min(purities))
    assert max(errs+deph+probs+opt)<1.e-11 and min(purities)<.51
    print('Inventory',dict(Counter(g[0] for g in phase.ops(3,8,9))))
    k,l,n=3,8,9
    print('example',k,l,n,'kernel',F[k,l],'P(out=1)',phase.single(k,l,n),'dephased',phase.single(k,l,n,'dephase'))
    grid=np.linspace(.01,.99,25)
    p,r=np.meshgrid(grid,grid)
    err=0
    for n in (1,16,128):
        q=phase.response(p,r,n)
        scale=phase.single(phase.IDX[:,None],phase.IDX[None,:],n)
        independent=phase.binmass(grid)@scale@phase.binmass(grid).T
        err=max(err,np.max(abs(q.T-independent)))
    print('pilot averaging error',err)
    assert err<2.e-13
    for bad in ([1,1],[0,0],[-1,2],[.2,.8]):
        try:estimator.fit(np.array([[.1],[.7],[.3],[.7]]),1,'submit',1,submit=lambda *args:bad)
        except ValueError:continue
        raise AssertionError('Incomplete readout accepted')

def demo(check_only=False):
    folder=Path('demo');rng=np.random.default_rng(703540)
    a=rng.integers(2,size=(48,3));a[:,1]=a[:,0]^(rng.random(48)<.1)
    a[:,2]=a[:,0]^a[:,1]^(rng.random(48)<.1);X=(a+rng.random(a.shape))*.5
    if not check_only:
        folder.mkdir(exist_ok=True);np.save(folder/'rows.npy',X)
    else:assert np.array_equal(np.load(folder/'rows.npy'),X)
    S=64;records=[];meter=np.random.default_rng(13695);digest=hashlib.sha256()
    def run(text,shots):
        assert shots==1
        digest.update(text.encode())
        if len(records)%S==0:
            f=folder/('split_%02d.qasm'%(len(records)//S))
            if check_only:assert f.read_text()==text
            else:f.write_text(text)
        q=device.simulate(text)
        b=int(meter.random()<q);records.append([q,b]);return [1-b,b]
    model=estimator.fit(X,1,'submit',S,335231,run)
    assert model.resources['shots']==len(records)
    assert model.resources['ones']==sum(b for _,b in records)
    mass=model.pdf(bench.cells(Grid(3,1))).mean()
    assert abs(mass-1)<1.e-13
    result=dict(seed_tapes=335231,seed_meter=13695,shots_per_split=S,resources=model.resources,
                digest=digest.hexdigest(),factors=[[k,t.tolist()] for k,t in model.factors],records=records)
    path=folder/'fit.json'
    if check_only:
        orig=json.loads(path.read_text())
        assert np.allclose(orig.pop('records'),result.pop('records'),atol=1.e-12,rtol=0) and orig==result
    else:path.write_text(json.dumps(result,indent=1))
    print('demo',model.resources,'rules',model.rules,'integral',mass,'program sequence SHA256',digest.hexdigest())
if __name__=='__main__':check();demo()
