"""Generate and independently replay the small OpenQASM 2 examples."""
from pathlib import Path
import numpy as np,json,sys
import network_gate as ng,mesh_gate as mg,network as nw,mesh,cut_gate
import evaluate_net as ev
def examples():
    out={}
    def record(name,X,edges,q,graph=False,deph=False):
        compiler=mg if graph else ng
        text=compiler.compile_qasm(X,edges,deph)
        inv=cut_gate.inventory(text)
        if '--save' in sys.argv:Path(name+'.qasm').write_text(text)
        else:
            supplied=Path(name+'.qasm').read_text()
            assert cut_gate.inventory(supplied)==inv
            text=supplied
        if inv['width']<=17:
            R,leak=ng._raw_qasm(text);actual=R.diagonal().real
            if not deph:assert leak<1.e-20
        else:actual=cut_gate.qasm_law(text)
        err=float(max(abs(q-actual)));assert err<1.e-11
        out[name]=dict(inventory=inv,probabilities=q.tolist(),max_replay_error=err)
        print(name,inv['width'],'qubits, CX equiv',inv['cx_equiv'],'p(0)',q[0],'max error',err)
    x=np.array([.5,np.sqrt(.75)]);X=np.stack([x,x*[1,-1],x]);t=np.array([np.pi/4,np.pi/4])
    for key,s,p0 in [('plus',1,5/32),('minus',-1,11/32),('dephased',0,1/4)]:
        a=t*[1,s if s else 1]
        record('phase_'+key,X,a,np.array([p0,1-p0]),deph=not s)
    record('phase_reverse',X[[0,2,1]],t,x*x)
    # Independent positive roots, identical p(0) for all three inputs.
    X=np.array([[1,1,2,3],[1,1,3,2],[1,3,2,1]])/np.sqrt(15.)
    for key,s,p0 in [('plus',1,218/3375),('minus',-1,232/3375),('dephased',0,1/15)]:
        a=t*[1,s if s else 1]
        q=mesh.literal(X,[(0,1,a[0]),(0,2,a[1])]) if s else nw.random_weights(a)[0]@(X*X)
        assert abs(q[0]-p0)<1.e-12
        record('positive_'+key,X,a,q,deph=not s)
    cfg=ev.policy()
    data=np.random.default_rng(55).beta(2,3,size=(64,2));N=nw.fit(data,1)
    t=N.pulse(*cfg['net']);edges=mesh.schedule(t)
    for key,deph in [('coherent',False),('matched',True),('tuned',True)]:
        a=N.pulse(*cfg['deph'] if key=='tuned' else cfg['net'])
        q=nw.random_weights(a)[0]@(N.X**2) if deph else N.coherent(*cfg['net'])
        record('fit_star_'+key,N.X,a,q,deph=deph)
    record('fit_complete',N.X,edges,mesh.literal(N.X,edges),True)
    edges=mesh.schedule(N.pulse(.65,.20))
    record('fit_complete_tuned',N.X,edges,mesh.literal(N.X,edges),True)
    # A fully dephased 5-register mesh would exceed the full-wire replay limit.
    # Use a 3-register triangle with three distinct positive inputs instead.
    tri=[(1,2,np.pi/3),(0,1,np.pi/4),(0,2,-np.pi/4)]
    for key,deph in [('coherent',False),('matched',True)]:
        q=mesh.dephased(X,tri) if deph else mesh.literal(X,tri)
        record('triangle_'+key,X,tri,q,True,deph)
    return out
if __name__=='__main__':
    results=examples()
    if '--save' in sys.argv:Path('examples.json').write_text(json.dumps(results,indent=2))
    else:
        for k,v in json.loads(Path('examples.json').read_text()).items():
            assert results[k]['inventory']==v['inventory']
            np.testing.assert_allclose(results[k]['probabilities'],v['probabilities'],atol=1.e-12)
