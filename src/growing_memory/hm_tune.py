"""Matched 1,431-candidate search on development data. One graph per worker at a time."""
import numpy as np,sys,json,time
from pathlib import Path
import signed as sg,twopop as tp,dynamic as dy,study,memory as hm,rc_tune as old
def samples():
    rows=study.read('development.json')[::6];assert len(rows)==96
    groups={}
    for i,row in enumerate(rows):
        g,X,W,folds=sg.data(row)
        inp=[]
        for unit in folds:
            ax=tp.axis(unit,.93);b=tp.target(unit,0);F=dy.Frame(ax.r)
            V,S=dy.seed(ax,b,(*old.T,0.))
            inp.append([hm.Data(F,v,s) for v,s in zip(V,S)])
        groups.setdefault(F.m,[]).append((i,W.mean(0),inp))
    for m,rows in groups.items():
        idx,w,inp=zip(*rows)
        yield m,list(idx),np.stack(w),[hm.batch([a[j] for pair in inp for a in pair]) for j in range(len(old.T)+1)]
def evaluate(i):
    m,idx,truth,s=shared
    C=hm.Compiled(m,*old.P[i]);result=[]
    for X in (s if i==0 else s[:-1]):
        q=C.laws(X)['net'];avg=.5*(q[::2]+q[1::2])
        result.append(np.sqrt(np.maximum(0.,1.-(np.sqrt(avg)*truth).sum(1))))
    return result
def compute():
    import multiprocessing as mp
    global shared
    out=np.zeros((96,len(old.GRID)))
    start=time.perf_counter()
    for shared in samples():
        m,idx,truth,s=shared
        with mp.get_context('fork').Pool(8 if m==12 else 1) as pool:
            for i,res in enumerate(pool.imap(evaluate,range(len(old.P)))):
                for j,loss in enumerate(res):out[idx,j*len(old.P)+i]=loss
                if i%10==0:print(m,i,'elapsed',round(time.perf_counter()-start,2),flush=True)
    assert np.all(out>0)
    return out
def choose(data):
    d=np.load('rc_dev.npz')
    out={}
    for name,vals in (('net',data),('off',d['net']),('deph',d['deph']),('scalar',d['scalar'])):
        avg=vals.mean(0);j=np.flatnonzero(avg<=avg.min()+1.e-13)[0]
        out[name]=list(old.GRID[j]);print(name,out[name],avg[j])
    return out
if __name__=='__main__':
    data=np.load('hm_dev.npz')['net'] if '--read' in sys.argv else compute()
    p=choose(data)
    if '--save' in sys.argv:
        np.savez_compressed('hm_dev.npz',net=data);Path('hm_policy.json').write_text(json.dumps(p,indent=2))
    else:
        assert p==study.read('hm_policy.json')
        np.testing.assert_allclose(data,np.load('hm_dev.npz')['net'],rtol=0,atol=1.e-9)
