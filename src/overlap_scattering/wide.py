"""Benchmark multiscale pulses with exact dense evolution and test it against Python."""
import ctypes,subprocess,sys,time,json
from pathlib import Path
import numpy as np
import overlap as o, trials,truth
from roots import Grid
def setup():
    subprocess.run(['g++','-O3','-ffp-contract=off','-std=c++17','-fPIC','-shared','dense.cpp','-o','evolve.so'],check=True)
    lib=ctypes.CDLL(str(Path('evolve.so').resolve()))
    f=lib.evolve_dense
    f.argtypes=[ctypes.c_int,ctypes.c_void_p,ctypes.c_int]+[ctypes.c_void_p]*4
    f.restype=None
    return f
def dense(v,name):
    if not name.startswith('wide'):return o.run(v,name)
    D=len(v);seq=o.sequence(name,D.bit_length()-1)
    v=np.ascontiguousarray(v,dtype=np.complex128)
    p=np.stack([o.perm(D,j) for j,_ in seq]).astype(np.int32)
    t=np.array([a for j,a in seq],float);q=np.empty(D);g=np.empty(D,complex)
    kernel(D,v.ctypes.data,len(seq),p.ctypes.data,t.ctypes.data,q.ctypes.data,g.ctypes.data)
    assert min(q)>-1.e-10 and abs(sum(q)-1)<2.e-9 and max(abs(g)**2-q)<2.e-9
    q=q.clip(min=0.)
    return q/q.sum(),g
def checks():
    rng=np.random.default_rng(56882);errs=[]
    for m in (3,5,7,9):
        D=1<<m
        for mode in trials.WIDE:
            v=rng.normal(size=D)+1j*rng.normal(size=D);v/=np.linalg.norm(v)
            q,g=dense(v,mode);x,y=o.run(v,mode);errs.extend([max(abs(q-x)),max(abs(g-y))])
    print('max dense probability/amplitude error',max(errs),flush=True)
    assert max(errs)<1.e-11
def run():
    global kernel
    file=Path('wide.json')
    if '--read' in sys.argv:rows=json.loads(file.read_text())
    else:
        kernel=setup();checks();rows=[]
        orig=o.run
        def use(v,name):return dense(v,name) if name.startswith('wide') else orig(v,name)
        trials.o.run=use
        for l,(law,d,b) in enumerate(truth.CASES):
            g=Grid(d,b);W=truth.continuous_weights(law,g)
            for n in truth.SIZES:
                for j in range(6):
                    rows.append(trials.grid(g,W,law,n,1732350103+100000*l+n+j*31,('base','AB','wide','wide_weak')))
            print(law,len(rows),flush=True)
        if '--check' in sys.argv:
            old=json.loads(file.read_text())
            assert len(old)==len(rows)
            for x,y in zip(rows,old):
                for k in x['res']:assert np.allclose(x['res'][k],y['res'][k],atol=1e-10,rtol=0)
        else:file.write_text(json.dumps(rows,separators=(',',':')))
    trials.summary(rows)
if __name__=='__main__':run()
