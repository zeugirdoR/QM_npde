"""Only the December/January development data and synthetic observations are used."""
from pathlib import Path
import json, sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from fit import pilot, decode, _angles
import adaptive_magnifier as a

def run():
    pre=json.loads(Path(sys.argv[1]).read_text())
    assert pre['stage1']['job']=='dcsilth17j4s73dejr20'
    x=np.array(pre['stage1']['counts'])
    f=pilot(x)
    assert len(f)==24
    assert all(z['edge']==o['edge'] for z,o in zip(f,pre['stage1']['fits']))
    assert not any(z['fallback'] for z in f)
    v=np.array([z['vis_individual'] for z in f])
    bits=np.arange(8)[:,None]>>np.arange(3)&1
    target=[]; real=[]
    for i,z in enumerate(f):
        assert abs(np.delete(v,i).mean()-z['vis'])<1e-14
        y=x[i].sum(0);F=z['vis']
        pp=(y/y.sum()-(1-F)/8)/F
        q=np.where(bits,pp@bits,1-pp@bits)
        e=a.parse_edge_name(z['edge'])
        if e is None: sq=q.prod(1)
        else:
            h,j=e
            idx=bits[:,h]+2*bits[:,j]
            sq=np.bincount(idx,weights=pp)[idx]*q[:,3-h-j]
        p=a.exact_statevector(e,z['alpha'],z['theta'])
        real.append(p);target.append(np.sqrt(sq))
    err=np.max(abs(np.array(real)-target));assert err<3e-14
    S=[a.exact_statevector(a.parse_edge_name(r['edge']),r['alpha'],r['theta'])
       for r in pre['sources']]
    loss=1-(np.array(real)*S).sum(1)**2
    print('Old 24-source pooled pilot max absolute amplitude error vs audit',err)
    print('Pooled pilot mean infidelity / max angle',loss.mean(),np.arcsin(np.sqrt(loss.max())))
    assert abs(loss.mean()-.000710319655)<1e-7
    # Apply the original estimates to their own counts, never reinterpret those counts as pooled.
    estimates=decode(pre['stage1']['fits'],pre['stage2']['counts'])
    dev=0
    for p,q in zip(estimates,pre['estimates']):
        assert set(p)==set(q)
        for k in p:
            if k=='edge_name':assert p[k]==q[k]
            else:dev=max(dev,np.max(abs(np.asarray(p[k])-q[k])))
    print('Old 24-source stage 2 maximum numeric deviation across fields',dev)
    assert dev<1e-5
    assert _angles(np.array([0,1,1,1,1,1,1,1]),.9,None) is None
    rng=np.random.default_rng(271818)
    specs=a.draw_sealed_sources(rng,2,3,2)
    truth=np.array([a.exact_statevector(s.edge,s.alpha,s.theta) for s in specs])
    sim=np.array([rng.multinomial(750,.94*u**2+.06/8,size=4) for u in truth])
    g=pilot(sim)
    C={k:[] for k in ('flat+','flat-','bare+','bare-')}
    for s,t in zip(specs,g):
        U=a.exact_unitary_matrix(s.edge,s.alpha,s.theta)
        V=a.exact_unitary_matrix(a.parse_edge_name(t['edge']),t['alpha'],t['theta'])
        for k in C:
            psi=a.exact_magnifier_state(U,V,m=3,flat=k.startswith('flat'),swapped=k.endswith('-'))
            C[k].append(rng.multinomial(1000 if k.startswith('flat') else 125,.88*psi**2+.12/8,size=4))
    final=decode(g,C)
    json.dumps([f,estimates,g,final],allow_nan=False)
    assert len(final)==len(specs)
    print('Synthetic pooled N=7, graph matches',sum(z['edge_name']==a.edge_name(s.edge) for z,s in zip(final,specs)))
    print('PASS')
if __name__=='__main__':run()
