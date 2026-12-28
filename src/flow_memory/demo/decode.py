"""Decode all 6-bit outcomes. Usage: python decode.py arm0.json arm1.json"""
import json,sys,math
from pathlib import Path
def estimate(records,ref):
    if len(records)!=2:raise ValueError('Two arms required')
    S=[sum(d.values()) for d in records]
    if not math.isclose(S[0],S[1],rel_tol=1.e-12) or S[0]<=0:raise ValueError('Use equal positive shot totals')
    z=[0.,0.,0.]
    for rec in records:
        for bits,count in rec.items():
            if len(bits)!=6 or set(bits)-set('01') or count<0:raise ValueError('Use six-bit keys and nonnegative frequencies')
            for i in range(3):z[i]+=(1-2*int(bits[4-2*i]))*count/sum(S)
    mean=sum(z)/3
    low,high=-1.,2.
    for _ in range(64):
        t=(low+high)/2.
        gains=[1.]+[min(1.,max(0.,t+.5*u)) for u in z]
        if sum(gains[1:])<3*.65:low=t
        else:high=t
    assert abs(sum(gains)-2.95)<1.e-12
    c=ref['root_coefficients']
    p=[sum((-1)**((j&i).bit_count())*c[i]*gains[i] for i in range(4))**2/4 for j in range(4)]
    return dict(mean=mean,z=z,gains=gains[1:],mass=[u/sum(p) for u in p])
if __name__=='__main__':
    ref=json.loads(Path(__file__).with_name('reference.json').read_text())
    if len(sys.argv)==1:
        answer=estimate(ref['sample_counts'],ref)
        assert max(abs(a-b) for a,b in zip(answer['mass'],ref['sample_mass']))<1.e-12
    elif len(sys.argv)==3:answer=estimate([json.loads(Path(f).read_text()) for f in sys.argv[1:]],ref)
    else:raise SystemExit(__doc__)
    print(json.dumps(answer,indent=2))
