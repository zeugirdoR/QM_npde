"""Additional checks of interaction order, total angle, and classical grid resolution."""
import numpy as np,sys,json,study,time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from experiment import average,comp
import il_data as ds, il_test as test, interleaved as il, memory as hm, dynamic as dy,twopop as tp,s_test
def group(g,g0):
    i=np.arange(g0.M)
    return sum((((i>>(g0.bits*j))&(g0.B-1))>>(g0.bits-g.bits))<<(j*g.bits) for j in range(g.d))
def one(C,a,b,n,back=False):
    if not back:return C.out(a,b,n)
    s=C.x.copy()
    for i in range(n):
        il.sweep(s,b,True);il.sweep(s,a,False)
    F=dy.Frame(C.X.r)
    V=F.apply(s.T,True)
    return tp.normalize(np.einsum('ij,ij->j',V,V))
def job(row):
    g,X,W,folds=ds.data(row)
    a,b,n=test.cfg()['net']
    out=[]
    for v in folds:
        C=il.Joint(hm.history(v,il.P))
        out.append(dict(net=C.out(a,b,n),lumped=C.out(a*n,b*n,1),reordered=one(C,a,b,n,True),
                        strong=C.out(.12,.12,n),strong_reordered=one(C,.12,.12,n,True),
                        strong_lumped=C.out(.12*n,.12*n,1)))
    q={k:np.mean([v[k] for v in out],0) for k in out[0]}
    dist={k:test.H(q['strong' if k.startswith('strong') else 'net'],y) for k,y in q.items()}
    name=row['case'];fine=ds.grid(name,True)
    # The fine grid partitions exactly the same cube, with the same raw observations.
    full=s_test.controls(fine,X);tags=group(g,fine)
    for k in ('dual','quad'):
        q['projected_'+k]=np.bincount(tags,weights=full[k],minlength=g.M)
    loss=lambda v,w:float(np.sqrt(max(0.,1.-np.sqrt(tp.normalize(v))@w.mean(0))))
    res={k:loss(y,W) for k,y in q.items()}
    weight=W if name.startswith('sign') else np.load('weights_'+name+'.npy')
    for k in ('dual','quad'):res['fine_'+k]=loss(full[k],weight)
    return dict(case=name,n=row['n'],seed=row['seed'],part=row['part'],res=res,distance=dist)
def report(rows):
    assert len(rows)==768
    for r,z in zip(rows,study.read('il_main.json')+study.read('il_rep.json'),strict=True):
        assert r['seed']==z['seed'] and abs(r['res']['net']-z['res']['net'])<1.e-10
    for part in ['main','rep']:
        for stress in [False,True]:
            w=[r for r in rows if r['case'].startswith('sign')==stress and r['part']==part]
            print(part,'HIGHER' if stress else 'ORDINARY',len(w),'net minus other, paired interval, mean H between predictions if applicable')
            for k in w[0]['res']:
                y='strong' if k.startswith('strong') else 'net'
                print(k,average(w,k),study.interval(w,y,k),np.mean([r['distance'][k] for r in w]) if k in w[0]['distance'] else '')
if __name__=='__main__':
    if '--read' in sys.argv:report(study.read('il_controls.json'));sys.exit()
    with ProcessPoolExecutor(6) as pool:rows=list(pool.map(job,ds.jobs('main')+ds.jobs('rep'),chunksize=3))
    report(rows)
    if '--save' in sys.argv:Path('il_controls.json').write_text(json.dumps(rows,separators=(',',':')))
    else:
        for r,v in zip(rows,study.read('il_controls.json'),strict=True):
            assert r['seed']==v['seed'] and max(abs(a-v['res'][k]) for k,a in r['res'].items())<2.e-9
