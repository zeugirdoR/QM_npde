"""Test for simultaneous reduction to 1x1 or 2x2 address blocks."""
import numpy as np,truth,rewrite as r,study as sc,turns as tr
def witness(f):
    seq=f.specs(1.,1.);d=f.g.d
    def apply(step,x):return r.proj(f.g,x,step)
    z=0.
    for i in range(d):
        A,B=seq[2*i:2*i+2];C=seq[2*((i+1)%d)+1]
        def comm(x):return apply(A,apply(B,x))-apply(B,apply(A,x))
        # C is the next Fourier-frame projection. Any 2x2 traceless commutator squares to a scalar.
        v=np.stack((f.s,apply(C,f.s)))
        first,second=comm(comm(v))
        z=max(z,float(np.linalg.norm(second-apply(C,first))))
    return z
def job(i):
    name,d,b=truth.CASES[i];g=r.Grid(d,b)
    rows=[z for z in sc.read('results.json') if z['case']==name]
    out=[]
    for row in rows:
        X=truth.data(name,g,row['n'],row['seed']);src=tr.source(g,X)
        a=witness(r.fit_source(g,src));b0=witness(r.fit_source(g,src,'F'))
        assert b0<1e-10
        out.append(dict(case=name,n=row['n'],seed=row['seed'],res={'sheared':a,'unsheared':b0}))
    return out
def report(rows):
    for name in ['all']+[a[0] for a in truth.CASES]:
        z=[r for r in rows if name=='all' or r['case']==name]
        x=np.array([r['res']['sheared'] for r in z])
        print(name,'larger-block witnesses',sum(x>1e-10),'of',len(z),'median and max',np.median(x),max(x),'max control',max(r['res']['unsheared'] for r in z))
if __name__=='__main__':sc.run(job,range(6),'algebra.json',report)
