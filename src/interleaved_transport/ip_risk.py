"""A local Hellinger risk identity for symmetric random alternatives around uniform."""
from ip import *
from scipy.linalg import hadamard
def run():
    g=Grid(6,1);D=g.M;d=D-1
    U=np.ones(D)/D;I=np.eye(d);F=hadamard(D).astype(float)[:,1:]
    assert np.allclose(F.T@F,D*I)
    count=1024
    rng=np.random.default_rng(798629521800)
    Z=rng.normal(size=(count,d));Z*=np.sqrt(d)/np.linalg.norm(Z,axis=1)[:,None]
    settings=policy(256,False)
    sets={}
    for n in [4096,65536]:
        truth=(1+Z@F.T/np.sqrt(n))/D
        assert truth.min()>0 and np.allclose(truth.sum(1),1.)
        P=rng.multinomial(n,truth)/n;sets[n]=(truth,P)
    results={}
    for name in ['scalar','hist','multi','matched','cut','deph','cross','walk','strong']:
        if name in ['hist','scalar']:
            beta=1. if name=='hist' else .5
            B=beta*I;l=0
        else:
            params,l=settings[name];s=Pulse(**params)
            T=table(g,s)
            assert np.max(abs(exact(U,T)-U))<1.e-12
            f=T.reshape(D,D,D)
            derivative=(f.mean(0)+f.mean(1))@F
            B=(1-l)*I+l*F.T@derivative/D
            h=rng.normal(size=d);eps=.00001
            p=U+eps*(F@h)/D
            y=U-eps*(F@h)/D
            lhs=(blend(p,exact(p,T),l)-blend(y,exact(y,T),l))@F/(2*eps)
            assert max(abs(lhs-h@B))<1.e-9
        bias2=float(np.sum((B-I)**2));noise=float(np.sum(B**2));extra=d*l*l
        assert abs(bias2+noise-d/2-2*np.sum((B-.5*I)**2))<1e-10
        out=dict(bias=bias2,noise=noise,shots=extra,ideal=bias2+noise,finite=bias2+noise+extra)
        for n,(truth,P) in sets.items():
            if name in ['hist','scalar']:
                q=z=(1-beta)*U+beta*P
            else:
                Q=exact(P,T);q=blend(P,Q,l)
                z=blend(P,rng.multinomial(n,Q)/n,l)
            for key,pred in [('ideal',q),('finite',z)]:
                h=dist(pred,truth);risk=8*n*h*h
                out[key+str(n)]=dict(H=float(h.mean()),risk=float(risk.mean()),se=float(risk.std(ddof=1)/np.sqrt(count)))
        results[name]=out
    return dict(replicates=count,results=results)
def show(db):
    for k,r in db['results'].items():
        print(k,'bias, noise, shot penalty',*[round(r[h],6) for h in ['bias','noise','shots']])
        for h in ('ideal','finite'):
            print(' ',h,round(r[h],4),*[', '.join('%s %.7f'%p for p in r[h+str(n)].items()) for n in [4096,65536]])
if __name__=='__main__':
    f=Path('ip_risk.json')
    db=json.loads(f.read_text()) if '--read' in sys.argv else run()
    show(db)
    if '--save' in sys.argv:f.write_text(json.dumps(db))
    else:
        ref=json.loads(f.read_text())
        for k,v in db['results'].items():
            for h in ['ideal','finite']:
                assert abs(v[h]-ref['results'][k][h])<1e-8
                for n in [4096,65536]:
                    assert abs(v[h+str(n)]['risk']-ref['results'][k][h+str(n)]['risk'])<1e-6
