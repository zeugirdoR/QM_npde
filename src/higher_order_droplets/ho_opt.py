"""Optimize the full continuum of parity/sign biases at each development angle."""
import ho_tune as dev
from ho_models import *
import il_data as ds,sys,json,time
from concurrent.futures import ProcessPoolExecutor
def amplitudes(row):
    g,X,W,folds=ds.data(row);w=W.mean(0)
    Y=np.zeros((2,len(dev.axis),2,g.M))
    for v in folds:
        C=il.Joint(hm.history(v,il.P))
        for i,t in enumerate(dev.axis):
            a=run(C,echo(t));b=run(C,echo(-t)) if i else a
            qp,qm=tri_laws(C,t) if i else (a,a)
            Y[0,i,0]+=a;Y[0,i,1]+=b;Y[1,i,0]+=qp;Y[1,i,1]+=qm
    Y/=len(folds)
    return Y,w
def solve(r):
    v=np.concatenate([a[0] for a in r],axis=-1)
    w=np.concatenate([a[1] for a in r])/len(r);s=np.load('ho_dev.npz')
    rows=[]
    for i,k in enumerate(['echo','tri']):
        for j,t in enumerate(dev.axis):
            a,b=v[i,j];z=(a+b)/2;d=(a-b)/2
            def objective(x):
                q=np.maximum(z+x*d,0.)
                return 4.*(1.-np.sqrt(q)@w)
            def derivative(x):
                q=z+x*d
                return -2.*(w@(d/np.sqrt(np.maximum(q,1.e-200))))
            if not j:opt=0.
            elif derivative(-1.)>=0.:opt=-1.
            elif derivative(1.)<=0.:opt=1.
            else:
                lo,hi=-1.,1.
                for it in range(56):
                    m=(lo+hi)*.5
                    if derivative(m)<0.:lo=m
                    else:hi=m
                opt=.5*(lo+hi)
            u=objective(opt);e=objective(0.)
            for x,l in [(1,j),(-1,j+len(dev.axis)-1 if j else 0)]:
                assert abs(objective(x)-s[k][:,l].mean())<5.e-14
            assert u<=min(objective(1.),objective(-1.),e)+1.e-13
            rows.append(dict(kind=k,t=t,bias=opt,I=u,even=e,gain=e-u,derivative_at_zero=derivative(0.)))
    return rows
def show(rows):
    for k in ['echo','tri']:
        r=[z for z in rows if z['kind']==k]
        base=r[0]['I']
        for name,row in [('minimum',min(r,key=lambda z:z['I'])),('gap',max(r,key=lambda z:z['gain'])),('safe',max([z for z in r if z['I']<=base],key=lambda z:z['gain']))]:
            print(k,name,row)
        print('interior optima',sum(abs(z['bias'])<1. for z in r[1:]))
if __name__=='__main__':
    path='ho_opt.json'
    if '--read' in sys.argv:show(study.read(path));sys.exit()
    with ProcessPoolExecutor(8) as pool:rows=solve(list(pool.map(amplitudes,study.read('development.json')[::6])))
    show(rows)
    if '--save' in sys.argv:Path(path).write_text(json.dumps(rows,indent=1))
    else:
        for x,y in zip(rows,study.read(path),strict=True):
            assert abs(x['I']-y['I'])<1.e-10 and abs(x['gain']-y['gain'])<1.e-10
