"""Independent probability, variance, and fitted schedule checks."""
from collective import *
from group_gate import build,verify
from grprank_transfer import RowTransfer
def tests():
    rng=np.random.default_rng(879631337)
    errors=[0.]*5;queries=0;large=[];small=0
    for g,m,b in [(2,3,1),(3,4,2),(4,3,1),(5,2,1),(6,2,1),(8,2,1)]:
        grid=Grid(m//b,b)
        for rep in range(2):
            x=list(map(int,rng.integers(grid.M,size=g)))
            if rep:x=[(grid.M-1)*(i%2) for i in range(g)]
            for mode in ['pi','half','mid','deph']:
                r=Rule(mode,g,1.35,.7)
                Y=(np.arange(1<<(m*g))[:,None]>>(m*np.arange(g)))%grid.M
                v=run(grid,r,np.tile(x,(len(Y),1)),forced=Y);queries+=len(v)
                errors[0]=max(errors[0],abs(v.sum()-1))
                if mode in ('pi','half'):
                    P,V=verify.logical(x,b,m,r.a,r.u,r.phi())
                    errors[1]=max(errors[1],max(abs(v-abs(np.asarray(V))**2)))
                    if g*m<=12:
                        src=build.circuit(x,b,m,r.a,r.u,r.phi(),merge=True)
                        pp,psi,counts=verify.physical(src,m,g)
                        errors[2]=max(errors[2],max(abs(v-abs(np.asarray(psi))**2)));small+=1
                elif g*m<=10 or mode=='deph':
                    P=verify.dephased(x,b,m,r.a,r.u,mode)
                else:continue
                q=sum(np.bincount(y,weights=v,minlength=grid.M) for y in Y.T)/g
                errors[3]=max(errors[3],max(abs(q-P)))
    for n in [256,4096,65536]:
        for g in [2,4,8]:
            s,l=fitted(n,'coh'+str(g));grid=Grid(4,3)
            x=list(map(int,rng.integers(grid.M,size=g)))
            code=build.circuit(x,3,12,s.a,s.u,s.phi(),merge=True)
            target=16*12*(g-1)-8*12+g*11*(1 if s.mode=='pi' else 2)
            assert code.count('measure ')==g*12 and code.count('cx ')+code.count('cz ')==target
            # All g rows of a measured group contribute to observations of each event.
            F=RowTransfer(x,12,3,s.a,s.u,s.phi())
            S=16384
            Y=run(grid,s,np.tile(x,(S,1)),n+g+103)
            for j in range(12):
                assert np.all(((Y>>j)&1).sum(1)==sum((v>>j)&1 for v in x))
            for mask in [9,73,585,4095]:
                val=x[0]&mask
                q=F.pooled(val,mask=mask)
                visits=((Y&mask)==val).mean(1)
                mean=float(visits.mean());se=visits.std(ddof=1)/np.sqrt(S)
                err=abs(mean-q);errors[4]=max(errors[4],err)
                assert err<=6*se+4./S,(g,n,err,se)
                large.append(dict(n=n,g=g,inputs=x,twoqubit=target,value=val,mask=mask,prob=q,estimate=mean,se=float(se),abs_error=err))
    print('Forced joint entries',queries,'physical replays',small,'max errors',errors[:4])
    print('Fitted group event checks',len(large),'Monte Carlo max discrepancy',errors[4])
    assert max(errors[:4])<1.e-11
    return dict(errors=list(map(float,errors)),joint=queries,replays=small,events=large)
if __name__=='__main__':
    f=Path('grp_check.json');r=tests()
    if '--save' in sys.argv:f.write_text(json.dumps(r,indent=1))
    else:
        for x,y in zip(r['events'],json.loads(f.read_text())['events'],strict=True):
            assert x['inputs']==y['inputs'] and abs(x['prob']-y['prob'])<1e-10
