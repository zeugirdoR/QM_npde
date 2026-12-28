"""Exact Schmidt spectrum across every adjacent column cut for representative groups."""
from grp_study import *
from grp_rank import sector,forward
def rank(grid,s,x):
    g=s.g;columns=[];m=grid.m;ranks=[]
    for k in range(m):
        j=(k%grid.d)*grid.bits+k//grid.d
        z=sum(int((v>>j)&1)<<r for r,v in enumerate(x))
        amp=forward(g,z,s.a*2**(-s.u*(j%grid.bits)))
        bits=sector(g,z.bit_count())[3]
        columns.append((amp,bits))
    for (a,left),(b,right) in zip(columns[:-1],columns[1:]):
        energy=left@right.T
        phase=1.-2.*(energy%2) if s.mode=='pi' else np.array([1.,1j,-1.,-1j])[energy%4]
        J=a[:,None]*phase*b
        w=np.linalg.svd(J,compute_uv=False)**2
        assert abs(w.sum()-1)<2e-12
        ranks.append(int(np.searchsorted(w.cumsum(),.999))+1)
    return ranks
def evaluate():
    rows=[]
    for r in records(False):
        grid,X,ids,p,w=prep(r);z=data(ids,r,False).reshape(-1,8)[0]
        s,l=fitted(r['n'],'coh8')
        out={k:rank(grid,a,z) for k,a in [('fitted',s),('strong',Rule('pi',8,np.pi/2,0.))]}
        rows.append(dict(seed=r['seed'],n=r['n'],case=r['case'],group=z.tolist(),**out))
    return rows
def show(rows):
    for n in ds.SIZES:
        for k in ['fitted','strong']:
            for signed in [False,True]:
                w=np.array([r[k] for r in rows if r['case'].startswith('sign')==signed and r['n']==n])
                v=w.max(1)
                print(n,k,'signed' if signed else 'ordinary','size',len(v),'median over cuts',np.median(w),'med,p90,max of group maxima',np.median(v),np.percentile(v,90),v.max())
if __name__=='__main__':
    f=Path('grp_fitted.json');rows=json.loads(f.read_text()) if '--read' in sys.argv else evaluate();show(rows)
    if '--save' in sys.argv:f.write_text(json.dumps(rows))
    else:assert rows==json.loads(f.read_text())
