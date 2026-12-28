"""A three-dimensional, 256-row end-to-end example with seven nonconstant modes."""
from tri import *
from tri_gate import verify
from demo.decode import estimate as physical_decode
from collections import Counter
import sys
def demo(save):
    counts=[[17,8,6,5,7,9,10,24],[18,8,7,4,6,11,8,23],[15,9,7,6,7,10,7,24]]
    centers=((np.arange(8)[:,None]>>np.arange(3))%2+.5)/2
    rows=[np.repeat(centers,a,0) for a in counts]
    for i,v in enumerate(rows):np.random.default_rng(221+i).shuffle(v)
    X=np.concatenate(rows);g=Grid(3,1);src=source(g,X);r=fitted(256);p=Path('demo')
    assert len(X)==256 and list(src[4])==[86,85,85]
    z,ph,k=inputs(src,r);u,b=run(z,ph,r,64,1417,True)
    [(offset,n,code)]=list(programs(X,1))
    path=p/'threefold.qasm'
    if save:path.write_text(code)
    v=verify.physical(path.read_text())
    a=verify.logical(z.tolist(),ph.tolist(),r.g,r.d,r.R)
    assert verify.err(v,a)<1.e-11 and code.count('cx ')==6*9*r.R and n==64
    freq=dict(Counter(format(int(t),'07b') for t in b@(1<<np.arange(7))))
    law={format(i,'07b'):h for i,h in enumerate(verify.law(v))}
    result=dict(input_counts=counts,rule=asdict(r),root=src[1].tolist(),modes=src[3][k].tolist(),initial=z.tolist(),
                phases=ph.tolist(),counts=freq,mass=from_words(X,b,1)[1].tolist())
    result['exact']=physical_decode(law,result)
    assert abs(np.array(physical_decode(freq,result)['mass'])-result['mass']).max()<1.e-11
    assert abs(np.array(result['exact']['mass'])-fit(g,X,r,0)).max()<1.e-11
    path=p/'reference.json'
    if save:path.write_text(json.dumps(result,indent=2))
    assert np.allclose(json.loads(path.read_text())['exact']['mass'],result['exact']['mass'],rtol=0,atol=1e-10)
    print('Example',result['mass'],result['initial'],result['phases'])
if __name__=='__main__':demo('--save' in sys.argv)
