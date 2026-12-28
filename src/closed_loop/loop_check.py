from closed import *
from loop_gate import build,verify
def check():
    rng=np.random.default_rng(5173307);err=0.;total=0;mc=0.;ng=0
    for g,b,d in [(2,1,12),(2,2,6),(4,1,6),(4,3,4),(4,4,3),(6,2,4),(8,3,3)]:
        grid=Grid(d,b)
        for L in (1,2,3):
            for phi in (pi/4,pi/2,pi,1.13):
                rows=rng.integers(grid.M,size=g).tolist()
                s=Rule('coh',g,.61,1.9,phi,L)
                v=run(grid,s,[rows],probs=True);amp=verify.logical(rows,b,d,s.a,s.u,s.phi,s.L)
                p=np.abs(amp)**2
                err=max(err,float(max(abs(p-v))),abs(1-v.sum()))
                total+=len(v)
    print('Exact entries',total,'max probability and norm error',err,flush=True)
    assert err<1.e-11
    for g,b,d in [(2,2,3),(4,1,3)]:
        x=[3,6,1,4][:g];grid=Grid(d,b)
        S=60000
        for L in (1,2,3):
            for mode in ('coh','cut','mid','deph'):
                s=Rule(mode,g,.65,.61,pi/2,L)
                if mode=='coh':v=run(grid,s,[x],probs=True)
                else:v=verify.projector_control(x,b,d,s.a,s.u,s.phi,L,mode)
                ref=np.zeros(grid.M)
                for j,p in enumerate(v):
                    for a in build.decode(x,b,d,j):ref[a]+=p/g
                Y=run(grid,s,np.tile(x,(S,1)),rng.integers(1<<32));ng+=len(Y)
                ys=np.array([(Y==i).mean(1) for i in np.unique(Y)])
                z=ys.mean(1);se=ys.std(1,ddof=1)/np.sqrt(S)
                delta=abs(z-ref[np.unique(Y)])
                assert (delta<6*se+5/S).all() and abs(sum(ref[np.unique(Y)])-1)<5/S
                mc=max(mc,float(max(delta)))
                for k in range(d):assert np.all(np.sort((Y>>(b*k))%grid.B,1)==np.sort((np.array(x)>>(b*k))%grid.B))
    print('Control and coherent shots',ng,'max pooled MC discrepancy',mc)
    return dict(entries=total,error=float(err),shots=ng,mc=mc)
if __name__=='__main__':
    r=check()
    if '--save' in sys.argv:Path('loop_check.json').write_text(json.dumps(r))
