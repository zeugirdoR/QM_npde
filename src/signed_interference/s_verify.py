"""Spot checks for every population and the analytic signed tangents."""
import numpy as np
import study,signed as s,s_test,s_confirm,s_step,s_wide
def verify():
    rng=np.random.default_rng(9732);worst=0.;counts=0
    for n in (2,3,4,6,8,12):
        for x in (0.,.47,.93,1.):
            a=rng.uniform(-.23,.23,n*(n-1)//2)
            G=s.pa.moments(s.dense(n,a,x,True)[0])[s.pa.xor(n)]
            assert abs(G-s_wide.dephgram(n,a,x)).max()<1.e-11
    rows=study.read('s_results.json')
    for name in sorted({r['case'] for r in rows}):
        row=next(r for r in rows if r['case']==name)
        _,_,_,folds=s.data(row)
        for v in folds:
            f=v.f
            for x in (0.,.35,.93,.99):
                q,D,J,G=v.geom(x)
                h=1.e-5
                b=rng.normal(size=len(J));b/=np.linalg.norm(b)
                z=f.batch(s.dense(f.n,np.stack((b*h,-b*h,b*0)),x))
                assert abs(q-z[2]).max()<1.e-11
                err=float(abs((z[0]-z[1])/(2*h)-b@D).max())
                worst=max(worst,err);counts+=1
                assert err<1.e-9 and abs(D.sum(1)).max()<1.e-11
        new=s_test.job(row)
        assert max(abs(z-row['res'][k]) for k,z in new['res'].items())<1.e-9
    for r in study.read('s_step.json')['line']:
        for z in r['info']:assert z['steps'][-1]>=z['lower']-1.e-12 and z['lower']>=-1.e-14
    for r in study.read('s_confirm.json')[::100]:
        new=s_confirm.job(r)
        assert max(abs(z-r['res'][k]) for k,z in new['res'].items())<1.e-9
    print(counts,'arbitrary tangent checks, maximum error',worst)
    print('Verified dephased Gram matrices, finite-step bounds, nine primary and four replication records.')
if __name__=='__main__':verify()
