"""Execution counts for every primary four-bit memory fit and a product-law counterexample."""
from twin_summary import *
from twin_gate.build import circuit
def one(r):
    grid,X,W=ds.data(r)
    s=fitted(len(X),'coh');src=encode(grid,X);x,y=pulses(src,s)
    c=s.L*(12*(s.width-1)+2*np.count_nonzero(x,axis=1)+2*np.count_nonzero(y,axis=1))
    for i in (0,13,127,len(x)-1):
        assert circuit(x[i],y[i],s.gamma,s.L,1).count('cx ')==c[i]
    return dict(n=len(X),seed=r['seed'],cx=int(2*SHOTS*c.sum()),shots=int(2*SHOTS*len(x)),rounds=s.L)
def witness():
    # A population uniform on [0,.5)^2 has all observations in cell 00.
    grid=Grid(2,1);X=np.full((16,2),.25)
    s=Rule('coh',pi/8,2,4,True,1.,1.)
    src=encode(grid,X);assert np.allclose(src[3],[1,0,0,0])
    q=fit(grid,X,s,0,0);m=q.reshape(2,2);p=np.outer(m.sum(1),m.sum(0)).ravel()
    tc=float(q@np.log(q/p))
    assert abs(tc-.03734506759362)<1e-10
    return dict(q=q.tolist(),total_correlation=tc)
def show(db):
    print(db['witness'])
    for n in (0,*ds.SIZES):
        w=[r['cx'] for r in db['rows'] if not n or r['n']==n]
        print(n,min(w),np.median(w),max(w))
if __name__=='__main__':
    f=Path('twin_budget.json')
    if '--read' in sys.argv:db=read('budget')
    else:
        db=dict(witness=witness(),rows=[one(r) for r in records(False) if not r['case'].startswith('sign')])
        if '--save' in sys.argv:f.write_text(json.dumps(db))
        else:assert db['rows']==read('budget')['rows']
    show(db)
