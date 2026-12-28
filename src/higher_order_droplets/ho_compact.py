from ho_test import *
import ho_sparse,op_gates
def job_sparse(row):
    g,X,W,folds=ds.data(row)
    z=config()['cubic_opt'];laws=[];ref=[];bounds=[];cx=[]
    for v in folds:
        state=hm.history(v,il.P)
        c=il.Joint(state)
        q,b,_=ho_sparse.approximate(state,z)
        r=density(c,'cubic_opt',config())
        assert H(q,r)<=b+1.e-10
        laws.append(q);ref.append(r);bounds.append(b)
        cx.append(op_gates.counts(g.M,4*len(tp.axis(v,.93).U))['cx']+48*g.m)
    y=np.mean(laws,axis=0);u=np.mean(ref,axis=0)
    risk=lambda a:float(np.sqrt(max(0.,1-np.sqrt(a)@W.mean(0))))
    assert abs(risk(u)-row['res']['cubic_opt'])<1e-9
    return dict(case=row['case'],seed=row['seed'],n=row['n'],part=row['part'],res=dict(sparse=risk(y),echo=row['res']['echo']),H=H(y,u),bound=max(bounds),cx=cx)
def report_sparse(rows):
    for part in ['main','repeat']:
        for stress in [False,True]:
            w=[x for x in rows if x['part']==part and x['case'].startswith('sign')==stress]
            print(part,stress,'sparse H',average(w,'sparse'),'vs echo',comp(w,'echo','sparse'),'dist to cubic',np.mean([x['H'] for x in w]),'max bound',max(x['bound'] for x in w),'CX',np.median([c for x in w for c in x['cx']]))
if __name__=='__main__':
    path='ho_compact.json'
    if '--read' in sys.argv:report_sparse(study.read(path));sys.exit()
    data=study.read('ho_main.json')+study.read('ho_repeat.json')
    with ProcessPoolExecutor(10) as pool:rows=list(pool.map(job_sparse,data,chunksize=3))
    report_sparse(rows)
    if '--save' in sys.argv:Path(path).write_text(json.dumps(rows,separators=(',',':')))
    else:
        for x,y in zip(rows,study.read(path),strict=True):assert abs(x['res']['sparse']-y['res']['sparse'])<1e-9
