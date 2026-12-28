"""Read complete counts from the seven-qubit circuit. Standard library only."""
from pathlib import Path
import sys,json,math
def estimate(counts,ref):
    shots=sum(counts.values())
    if not math.isfinite(shots) or shots<=0:raise ValueError('Need at least one outcome')
    z=[0.]*7
    for bits,h in counts.items():
        if len(bits)!=7 or set(bits)-set('01') or h<0:raise ValueError('Use seven-bit strings with nonnegative frequencies')
        for j in range(7):z[j]+=(1.-2.*int(bits[-1-j]))*h/shots
    rho=ref['rule']['base'];k=ref['rule']['gain'];lo=-k;hi=1.+k
    for _ in range(64):
        t=(lo+hi)/2;h=[min(1.,max(0.,t+k*v)) for v in z]
        if sum(h)<7*rho:lo=t
        else:hi=t
    c=ref['root'];a=[1.]*8
    for i,v in zip(ref['modes'],h,strict=True):a[i]=v
    q=[sum((-1)**((j&i).bit_count())*c[i]*a[i] for i in range(8))**2/8 for j in range(8)]
    return dict(means=z,gains=h,mass=[u/sum(q) for u in q])
if __name__=='__main__':
    ref=json.loads(Path(__file__).with_name('reference.json').read_text())
    counts=ref['counts'] if len(sys.argv)==1 else json.loads(Path(sys.argv[1]).read_text())
    result=estimate(counts,ref)
    if len(sys.argv)==1:assert max(abs(a-b) for a,b in zip(result['mass'],ref['mass']))<1.e-10
    print(json.dumps(result,indent=2))
