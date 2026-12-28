"""Counts for the entire coherent four-row schedule, before routing or hardware optimization."""
from loop_study import *
from loop_gate.build import circuit
def work(r):
    grid,X,ids,p,w=prep(r);d=grid.d
    s,l=fitted(r['n'],'coh4');g=s.g;h=g//2
    rows=data(ids,r).reshape(-1,g);k=np.arange(d)
    active=np.zeros((len(rows),g,d),bool)
    for i in range(h):
        j=h+(i+k)%h
        skip=((rows[:,i,None]^rows[:,j])>>(k*grid.bits))%(1<<grid.bits)!=0
        active[:,i,:]=skip;active[:,j,k]=skip
    coeff=1 if s.phi==pi else 2
    phases=(active & np.roll(active,-1,axis=2)).sum((1,2))
    n=active[:,:h].sum((1,2))
    compact=s.L*coeff*phases
    expanded=compact+8*grid.bits*n
    for idx in (0,len(rows)-1):
        for flag,counts in [(False,compact),(True,expanded)]:
            code=circuit(rows[idx],grid.bits,d,s.a,s.u,s.phi,s.L,physical_rows=flag)
            assert code.count('cx ')+code.count('cz ')==counts[idx]
    return dict(seed=r['seed'],n=r['n'],case=r['case'],shots=len(rows),qubits=h*d,active_switches=int(n.sum()),compact=int(compact.sum()),expanded=int(expanded.sum()))
def show(rows):
    for n in [0,*ds.SIZES]:
        w=[r for r in rows if n==0 or r['n']==n]
        for k in ('qubits','shots','compact','expanded'):
            print(n,k,np.median([r[k] for r in w]),min(r[k] for r in w),max(r[k] for r in w))
if __name__=='__main__':
    f=Path('loop_budget.json')
    if '--read' in sys.argv:rows=json.loads(f.read_text())
    else:
        rows=[work(r) for r in records(False) if not r['case'].startswith('sign')]
        if '--save' in sys.argv:f.write_text(json.dumps(rows))
        else:assert rows==json.loads(f.read_text())
    show(rows)
