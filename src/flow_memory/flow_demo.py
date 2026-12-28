"""Produce a small pair of fitted gate programs and check the counts decoder."""
from flow import *
from flow_gate import verify
from demo.decode import estimate as physical_decode
from collections import Counter
import sys
def demo(save):
    counts=[[56,24,12,36],[49,30,12,37]]
    X=np.concatenate([np.repeat([[.25,.25],[.75,.25],[.25,.75],[.75,.75]],a,0) for a in counts])
    np.random.default_rng(771).shuffle(X[:128]);np.random.default_rng(78).shuffle(X[128:])
    g=Grid(2,1);src=source(g,X);r=fitted(256);x=angles(src,r);p=Path('demo')
    z,w=run(x,r,64,1921,True);freq=[];laws=[]
    for j,n,code in programs(X,1):
        f=p/('arm%d.qasm'%j)
        if save:f.write_text(code)
        y=x[:,::-1 if j else 1];a=verify.physical(f.read_text());b=verify.logical(y.ravel().tolist(),(r.lam*np.sin(y[:,0])**2).tolist(),r.g,r.d,r.layout)
        assert verify.err(a,b)<1.e-12 and code.count('cx ')==15 and n==32
        freq.append(dict(Counter(format(t,'06b') for t in w[j*n:(j+1)*n]@[1,4,16])))
        laws.append({format(i,'06b'):u for i,u in enumerate(verify.law(a))})
    result=dict(counts=counts,pilot=src[0].tolist(),root_coefficients=src[1].tolist(),
                sample_counts=freq,sample_mass=decode(src,r,z).tolist(),exact=physical_decode(laws,dict(root_coefficients=src[1].tolist())))
    assert np.max(abs(np.array(physical_decode(freq,result)['mass'])-result['sample_mass']))<1.e-12
    assert np.max(abs(np.array(result['exact']['z'])-exact(x,r)))<1.e-12
    f=p/'reference.json'
    if save:f.write_text(json.dumps(result,indent=2))
    assert np.allclose(json.loads(f.read_text())['exact']['mass'],result['exact']['mass'],rtol=0,atol=1e-12)
    print(result['exact'])
if __name__=='__main__':demo('--save' in sys.argv)
