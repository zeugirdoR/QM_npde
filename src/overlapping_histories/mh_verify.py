"""Connect ideal physical programs to the exact benchmark and recheck individual fits."""
import mh_test as mt
from mh import *
from interferometer_programs import build,verify
def programs():
    p=Path('interferometer_programs')
    db=json.loads((p/'verified.json').read_text())['programs']
    errors=[]
    for c in json.loads((p/'manifest.json').read_text()):
        x,m,b,L,a,t,mask=[c[k] for k in ['x','m','bits','L','a','tau','mask']]
        g=Grid(m//b,b);V=launch(g,a,L)
        if c['collide']:
            u=V.T@(V[:,x]*np.exp(-1j*t*count(m))*(-1.)**count(m)[np.arange(1<<m)&mask])
            q=abs(u)**2
            if not mask:errors.append(max(abs(q-kernel(g,a,t,V,L,sub=x)[:,0])))
        else:
            assert not mask
            q=flip(np.eye(g.M)[x],rates(g,'free',a,t,L))
        errors.append(max(abs(np.array(db[c['file']]['probabilities'])-q)))
    assert max(errors)<1e-12 and len(db)==56
    print(len(db),'programs vs compiled estimator, worst discrepancy',max(errors))
    g=Grid(2,2);X=np.random.default_rng(44329).random((17,2))
    for n in [4096,65536]:
        a,t,l=policy(n)['net'];K=kernel(g,a,t)
        outs=[]
        for row in X:
            x=build.row_label(row.tolist(),2); assert x==g.labels(row[None,:])[0]
            for prob in [0.,1.]:
                program=draw_program(row[None,:],2,np.random.default_rng(119),cfg=(a,t,prob))
                q,w,leak,_=verify.physical(program,g.m)
                assert leak<1.e-12 and max(abs(np.array(q)-(K[:,x] if prob else np.eye(g.M)[x])))<1e-12
                outs.append(np.array(q)*(l if prob else 1-l))
        q=fit(X,2,cfg=(a,t,l))[1]
        assert max(abs(q-sum(outs)/len(X)))<1e-12
    print('Policy-specific physical programs and empirical mixture agree.')
def refit():
    rows=json.loads(Path('mh_main.json').read_text())
    picks=[next(r for r in rows if r['case']==k and r['n']==n and r['part']==part)
             for k in ['sign4','curve','blocks'] for n in mt.ds.SIZES for part in ['main','repeat']]
    for r in picks:
        g,X,W=mt.ds.data(r)
        for key in ['net','local','free','second','pinch','pop','smooth','product']:
            _,q=fit(X,g.bits,key)
            assert abs(mt.score(q,W.mean(0))-r['res'][key])<1e-10
        assert abs(mt.score(mt.model.pilot(g,X)[1],W.mean(0))-r['res']['pilot'])<1e-10
        assert abs(mt.score(mt.droplet.spectral(g,X),W.mean(0))-r['res']['spectral'])<1e-10
    print('Verified',len(picks)*10,'held-out fits against snapshots.')
if __name__=='__main__':programs();refit()
