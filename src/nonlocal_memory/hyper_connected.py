"""Full 60-qubit density experiment with finite shots on one connected graph."""
from hyper_global import *
from hyper_rank import Graph,dense
def overlap(z):
    x=1.-2.*z.reshape(-1,4);a=x[:,0]*x[:,2];b=x[:,1]*x[:,3]
    return a*(b.sum()-b)/(len(b)-1)
def validate():
    rng=np.random.default_rng(8152);err=0.
    for mask in range(8):
        g=Graph(rng.uniform(-1.5,1.5,12),4,pi/6,pi/6,mask)
        P,bits=dense(g)
        for i in rng.choice(len(P),10,p=P/P.sum()):
            y=bits[i];h,sc=g.conditioned(y[:,1:])
            err=max(err,float(abs(h.weight(y[:,0])*np.exp(sc)-P[i])))
    assert err<1.e-12
    return err
def data(c,n,j):
    g=Grid(4,1);base=22959036000639+(c*100000+n)*100+j
    rng=np.random.default_rng(base)
    # One four-coordinate signal, or simultaneous agreement on every nonzero mode.
    p=(1.+.65*(-1.)**np.array([i.bit_count() for i in range(16)]))/16 if not c else .72/16+.28*(np.arange(16)==0)
    X=((rng.choice(16,size=n,p=p)[:,None]>>np.arange(4)&1)+rng.random((n,4)))*.5
    return g,X,np.sqrt(p),base
def evaluate_small(idx):
    c,n,j=idx
    g,X,w,sd=data(c,n,j);src=source(g,X)
    R=fitted(n);x=angles(src,R).reshape(-1,4);m=len(x)
    rng=np.random.default_rng(sd+797304391)
    t=time.perf_counter()
    graphs=[Graph(x,4,R.phi,R.eta,i) for i in range(8)]
    z=sum((-1)**(1+(i%8).bit_count())*overlap(graphs[i%8].draw(rng)) for i in range(S))/S
    sampled=decode(src,R,z.reshape(-1,3))
    elapsed=(time.perf_counter()-t)*1000
    u=sum((-1)**(1+(i%8).bit_count())*overlap(rng.integers(0,2,size=m*4)) for i in range(S))/S
    means=global_means(x,R.phi,R.eta)
    res={'pilot':H(src[0],w),'coh':H(sampled,w),'ideal':H(decode(src,R,means.reshape(-1,3)),w),
         'deph':H(decode(src,R,u.reshape(-1,3)),w),'self':H(fit(g,X,fitted(n,'self')),w),'pair':H(fit(g,X,fitted(n,'pair')),w)}
    return dict(case=['parity','spike'][c],n=n,seed=sd,res=res,err=float(np.mean((z-means)**2)),ms=elapsed)
def report(w):
    for c in ['all','parity','spike']:
        sub=[v for v in w if v['case']==c or c=='all']
        print(c,len(sub),{k:mean(sub,k) for k in sub[0]['res']},interval(sub,'coh','deph'),interval(sub,'coh','self'))
if __name__=='__main__':
    print('mask error',validate(),flush=True)
    if '--read' in sys.argv:rows=read('connected')
    else:
        with ProcessPoolExecutor(int(os.environ.get('HYPER_WORKERS','10'))) as pool:
            rows=list(pool.map(evaluate_small,product(range(2),[256,4096],range(12))))
        if '--save' in sys.argv:Path('hyper_connected.json').write_text(json.dumps(rows))
        else:
            for a,b in zip(rows,read('connected'),strict=True):
                assert a['seed']==b['seed'] and max(abs(v-b['res'][k]) for k,v in a['res'].items())<1.e-8
    report(rows)

def connected_programs(X,bits=1,shots=64):
    """Yield the eight connected programs for moderately sized complete registers."""
    from hyper_gate.build import circuit
    X=np.asarray(X);g=Grid(X.shape[1],bits)
    if shots<=0 or shots%8 or g.m%2 or g.m>8:raise ValueError('Use 2, 4, 6 or 8 address bits and positive multiples of 8 shots for the explicit connected compiler')
    r=fitted(len(X));x=angles(source(g,X),r).reshape(-1,4)
    G=matrix(r.phi,r.eta,m=len(x))
    for i in range(8):yield i,shots//8,circuit(x.ravel(),4,edges(G,i))

def connected_decode(X,outcomes,bits=1):
    """Decode all +/-1 outcomes supplied as arrays of bits in cyclic sign order."""
    X=np.asarray(X);g=Grid(X.shape[1],bits)
    words=np.asarray(outcomes,dtype=int)
    if words.ndim!=2 or not len(words) or len(words)%8 or g.m%2 or words.shape[1] != 4*(g.M-1) or not ((words==0)|(words==1)).all():raise ValueError('Supply one full bit array per shot in cyclic sign order')
    z=sum((-1)**(1+(i%8).bit_count())*overlap(word) for i,word in enumerate(words))/len(words)
    return g,decode(source(g,X),fitted(len(X)),z.reshape(-1,3))
