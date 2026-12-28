"""Turn one measured search record into a density model. Bit zero is least significant."""
import numpy as np
from math import pi
from search import direction

def decode(address,d,n,stages=4):
    """Return all records and a callable on ANY array of rows on [0,1)^d.
    The caller supplies one readout address as an integer, including all validity bits.
    """
    r=d-1;w=(2*n).bit_length();L=1<<w;D=1<<r;size=r+1+2*w
    if address<0 or address>=1<<(stages*size):raise ValueError('readout outside register')
    ans=[];coeff=[]
    def signed(a):return a if a<L//2 else a-L
    for j in range(stages):
        x=(address>>(j*size))&((1<<size)-1)
        b=x%D;valid=(x>>r)&1;c=signed((x>>(r+1))%L);s=signed(x>>(r+1+w))
        ans.append((b,valid,c,s))
        if valid:coeff.append((direction(b,d),(c+1j*s)/n))
    def density(X):
        X=np.asarray(X)
        if X.ndim!=2 or X.shape[1]!=d or not np.all((X>=0)&(X<1)):raise ValueError('invalid row')
        x=(X*4).astype(int)
        y=np.zeros(len(x));scale=0.
        for h,z in coeff:
            y+=(z*((-1j)**((x@h)%4))).real
            scale+=abs(z)
        return 1.+2*y/max(1.,2*scale)
    return ans,density
def verify():
    import json,device
    from pathlib import Path
    entries=json.loads(Path('demo/memory.json').read_text())
    for entry in entries:
        rows=np.array(entry['rows']);n,d=rows.shape
        p,_=device.simulate(Path('demo',entry['name']+'.qasm').read_text(),sparse=True)
        cells=np.indices((4,)*d).reshape(d,-1).T
        for k in p:
            rec,pdf=decode(k,d,n)
            out=pdf((cells+.5)/4)
            assert min(out)>-1e-12 and abs(out.mean()-1.)<1e-12
            seen=set()
            for b,v,c,s in rec:
                z=(1j**((rows@direction(b,d))%4)).sum()
                assert z==c+1j*s
                assert v==int(c*c+s*s>=entry['limit'] and b not in seen)
                if v:seen.add(b)
    print('All nonzero memory circuit records gave normalized densities')
if __name__=='__main__':verify()
