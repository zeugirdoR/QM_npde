"""Optional compact-channel interface. No network or device use on import."""
from pathlib import Path
from tempfile import TemporaryDirectory
from math import log
import numpy as np
import quantum as q, bath
from roots import validation_loss,Grid

def all_counts(mapping,m,shots):
    data=np.zeros(1<<m,dtype=np.int64)
    for word,n in mapping.items():
        if not isinstance(word,str) or len(word)!=m or set(word)-set('01') or type(n) is not int or n<0:
            raise ValueError('Malformed raw counts')
        data[int(word,2)]+=n
    if shots<1 or data.sum()!=shots:raise ValueError('Incomplete raw counts')
    return data

def fit_device(g,X,submit,S=65536):
    """submit(path, S) synchronously returns a raw count dictionary on the m output bits."""
    tr,v,n=g.split(X);log=[]
    def execute(n,key):
        width,gates,m=q.compressed(g,n,key)
        with TemporaryDirectory() as tmp:
            path=Path(tmp)/'program.qasm'
            path.write_text('\n'.join(q.export(width,gates,m))+'\n')
            counts=all_counts(submit(path,S),m,S)
        log.append(dict(key=key,width=width,gates=len(gates),counts=counts.tolist()))
        return counts
    options=[('none',0.)]+[(basis,z) for basis in bath.BASES for z in bath.CUTOFFS]
    best=min(options,key=lambda k:validation_loss((execute(tr,k)+.5)/(S+.5*g.M),v))
    return execute(n,best)/S,best,log

def test():
    from gatecheck import simulate
    import json
    n=np.array([15,18,3,2,13,12,3,5,2,1,14,13,4,3,13,14])
    ids=np.random.default_rng(272).permutation(np.repeat(np.arange(16),n))
    X=(((ids[:,None]>>np.array([0,2]))&3)+.5)/4
    g=Grid(2,2)
    rng=np.random.default_rng(53)
    def submit(path,S):
        p,v=simulate(path.read_text().splitlines())
        counts=rng.multinomial(S,p/p.sum())
        return {format(i,'04b'):int(a) for i,a in enumerate(counts)}
    a,key,log=fit_device(g,X,submit,4096)
    b,k,L,p=bath.simulate(g,X,4096,np.random.default_rng(53))
    print('End-to-end compact emulator, jobs, all shots, chosen basis and threshold',len(log),sum(sum(x['counts']) for x in log),key)
    print('Largest discrepancy in final frequencies versus analytical contraction',max(abs(a-b)))
    assert len(log)==18 and k==key and np.array_equal(a,b)
    for h in ({'0001':4095},{'101a':4096},{'01':4096},{'1010':-1,'1000':4097}):
        try:all_counts(h,4,4096)
        except ValueError:continue
        raise AssertionError('Accepted invalid counts')
    Path('example_record.json').write_text(json.dumps(log,indent=1))
    Path('example_fit.qasm').write_text('\n'.join(q.export(*q.compressed(g,n,key)))+'\n')
if __name__=='__main__':test()
