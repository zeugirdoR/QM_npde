"""Independent objective and gate checks for the streaming sampler."""
from alternating import *
from alt_gate import build,verify
def tests():
    rng=np.random.default_rng(879639815)
    errors=[0.]*5;queries=0;small=0;eta=[]
    for g,m,b in [(2,3,1),(3,4,2),(4,3,1),(5,2,1),(6,2,1),(8,2,1)]:
        grid=Grid(m//b,b)
        for rep in range(2):
            x=list(map(int,rng.integers(grid.M,size=g)))
            if rep:x=[(grid.M-1)*(i%2) for i in range(g)] if g<8 else [1,2,0,2,0,1,0,0]
            if g==8 and not rep:x=[1,0,0,0,0,0,0,0]
            for mode in ['pi','half','none','deph']:
                r=Rule(mode,g,1.35,.7,.4)
                Y=(np.arange(1<<(m*g))[:,None]>>(m*np.arange(g)))%grid.M
                if g==8:Y=Y[np.array([j.bit_count() for j in range(len(Y))])==sum(i.bit_count() for i in x)]
                v=run(grid,r,np.tile(x,(len(Y),1)),forced=Y);queries+=len(v)
                errors[0]=max(errors[0],abs(v.sum()-1))
                if mode!='deph':
                    P,V=verify.logical(x,b,m,r.a,r.u,r.c,r.phi())
                    ix=(Y<<(m*np.arange(g))).sum(1)
                    errors[1]=max(errors[1],max(abs(v-abs(np.asarray(V)[ix])**2)))
                    if g*m<=12:
                        src=build.circuit(x,b,m,r.a,r.u,r.c,r.phi(),merge=True)
                        pp,psi,counts=verify.physical(src,m,g)
                        errors[2]=max(errors[2],max(abs(v-abs(np.asarray(psi))**2)));small+=1
                else:P=verify.dephased(x,b,m,r.a,r.u,r.c,r.phi(),mode)
                q=sum(np.bincount(y,weights=v,minlength=grid.M) for y in Y.T)/g
                errors[3]=max(errors[3],max(abs(q-P)))
                order=[(k%grid.d)*b+k//grid.d for k in range(m)]
                mz=np.mean((np.array(x)[:,None]>>order)&1,0)
                for k in range(m-1):
                    t=np.sin(r.a*r.c*2**(-r.u*(k//grid.d)))**2
                    mz[k:k+2]=(1-t)*mz[k:k+2]+t*mz[k:k+2][::-1]
                errors[4]=max(errors[4],max(abs(mz-q@((np.arange(grid.M)[:,None]>>order)&1))))
    for b,m,x in [(1,3,[3,5,4,2]),(2,4,[9,6])]:
        grid=Grid(m//b,b);g=len(x);S=40000
        for mode in modes:
            r=Rule(mode,g,.65,.7,.5)
            chan=mode.split('_')[0]
            if chan in ('cut','mid','deph'):p=np.array(verify.dephased(x,b,m,r.a,r.u,r.c,r.phi(),chan))
            else:p=np.array(verify.logical(x,b,m,r.a,r.u,r.c,r.phi())[0])
            y=run(grid,r,np.tile(x,(S,1)),11715+modes.index(mode))
            assert np.all(np.array([i.bit_count() for i in range(grid.M)])[y].sum(1)==sum(i.bit_count() for i in x))
            z=np.array([(y==i).mean(1) for i in range(grid.M)])
            se=z.std(1,ddof=1)/np.sqrt(S)
            err=abs(z.mean(1)-p);assert (err<6*se+6/S).all()
            eta.append(dict(m=m,mode=mode,maximum=float(max(err))))
    assert max(errors)<1e-11
    print('Joint entries',queries,'QASM replays',small,'max errors',errors,'MC max',max(v['maximum'] for v in eta))
    return dict(errors=list(map(float,errors)),joint=queries,replays=small,mc=eta)
if __name__=='__main__':
    f=Path('alt_check.json');r=tests()
    if '--save' in sys.argv:f.write_text(json.dumps(r,indent=1))
    else:assert r['joint']==json.loads(f.read_text())['joint']
