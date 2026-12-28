"""Independent circuit, table, local law and 3-pair sampler checks."""
from xc_test import *
import xc_local
from xc_gate import verify
def geometry(g,s):return dict(m=g.m,bits=g.bits,a=s.a,u=s.u,kappa=s.k,L=s.L(g),phi=np.pi if s.mode=='cz' else np.pi/2)
def check():
    rng=np.random.default_rng(76146071);errors=defaultdict(float)
    def compare(k,x,y):
        v=np.max(np.abs(np.asarray(x)-np.asarray(y)));assert v<1e-10,(k,v);errors[k]=max(errors[k],float(v))
    root=Path('xc_gate')
    fixture=json.loads((root/'verified.json').read_text())['programs']
    seen=0
    for r in json.loads((root/'manifest.json').read_text()):
        if r['L']!=2 or any(r['masks']) or r['phi'] not in [np.pi,np.pi/2]:continue
        g=Grid(r['m']//r['bits'],r['bits']);s=Spec('cz' if r['phi']==np.pi else 'cs',r['a'],r['kappa'],r['u'],2)
        x,y=r['x'],r['xp'];D=g.M;v=window(g,s,np.full(D*D,x),np.full(D*D,y),0,np.arange(D*D))
        compare('window vs gate fixtures',v.reshape(D,D).sum(0),fixture[r['file']]['probabilities']);seen+=1
    print('Unmasked shallow fixtures',seen)
    for d,b in [(2,1),(3,1),(2,2),(3,2),(6,1)]:
        g=Grid(d,b);D=g.M
        for depth in (2,0):
            s=Spec('cz',.56,.74,.8,depth);T=bank(g,s,['cz','cs','deph','mid','walk'])
            for k in ('cz','cs','deph','mid'):
                for i in range(3):
                    x,y=map(int,rng.integers(D,size=2));ss=replace(s,mode=k)
                    q=T[k][x+D*y]
                    if k in ('cz','cs'):
                        p,w=verify.logical(x,y,**geometry(g,ss))
                        compare('sector vs independent',q,p)
                        if depth==2:
                            v=window(g,ss,np.full(D*D,x),np.full(D*D,y),0,np.arange(D*D))
                            compare('joint window vs full state',v,abs(np.array(w))**2)
                    if k=='deph':
                        compare('full dephasing',q,verify.fully_dephased(x,y,**geometry(g,ss)))
                    if depth==2 and k=='mid':compare('midpoint at L=2',q,T['deph'][x+D*y])
            z=rng.uniform(.1,.9);p=np.array([z**i.bit_count()*(1-z)**(g.m-i.bit_count()) for i in range(D)])
            for k,V in T.items():compare('homogeneous product',exact(p,V),p)
            if D<=16:
                P=rng.dirichlet(np.ones(D));ss=replace(s,mode='locals')
                M=sum(P[x]*P[y]*xc_local.conditional(x,y,d,b,ss.L(g),ss.a,ss.k,ss.u,np.pi/2) for x in range(D) for y in range(D))
                compare('local model',M,local_exact(P,g,ss))
                if D==4:
                    x,y=1,2
                    z=[]
                    for mask in range(D*D):
                        masks=[0]*(2*s.L(g)-1);masks[s.L(g)-1]=mask
                        z.append(verify.logical(x,y,**geometry(g,s),masks=masks)[0])
                    compare('midpoint masks',np.mean(z,0),T['mid'][x+D*y])
    print('Maximum errors',dict(errors))
    g=Grid(2,2);p=rng.dirichlet(.5*np.ones(g.M));x,y=rng.choice(g.M,size=(2,100000),p=p)
    for k in ['cross','coord','walk','localz','locals','cz','cs','deph']:
        s=Spec(k,.38,.34,1.,2)
        q=local_exact(p,g,s) if k.startswith('local') else exact(p,bank(g,s)[k])
        v=draw(g,s,x,y,741189);z=np.bincount(v,minlength=g.M)/len(x)
        print('Sampled vs exact',k,dist(q,z));assert dist(q,z)<.014
    for n in ds.SIZES:
        X=rng.random((n,2))
        for key in ['net','deep','shallow']:
            i,j,l,src=program(X,2,rng,key)
            prob,_,_=verify.physical(src,4);s,w=config(n,key)
            assert w==l
            compare('calibrated programs',prob,bank(g,s)[s.mode][i+16*j])
    print('Nine calibrated programs',errors['calibrated programs'])
def heldout():
    source=json.loads(Path('xc_refit.json').read_text());smax=0
    for row in source['rows'][::31]:
        g,X,W=ds.data(row)
        for k in ('echo','cross','walk','deph'):
            s,l=resolve(g,len(X),k,'fine')
            q=predict(g,X,s,l,65536,row['seed']+80949,row['seed']+170271)
            smax=max(smax,abs(score(q,W.mean(0))-row['res'][k]))
    assert smax<1e-9
    print('Direct refits on the follow-up',smax)
if __name__=='__main__':check();heldout()
