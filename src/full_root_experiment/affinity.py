"""Hellinger comparison of two positive pure density states by a return experiment."""
import json
from pathlib import Path
import numpy as np
import model,gates,device
from roots import Grid

def run(write=True):
    a=json.loads(Path('demo/outcomes.json').read_text())
    g=Grid(a['d'],a['bits']);t=a['tau'];X=a['ids'];Y=[0,4,4,9,8,7,8,5,5,4,3,12]
    u=gates.compile_ops(g,X,t,'exact');v=gates.compile_ops(g,Y,t,'exact')
    n=2*(g.m+g.d+1)-1
    text=['OPENQASM 2.0;','include "qelib1.inc";',f'qreg q[{n}];',f'creg c[{n}];']
    for name,*w in u+gates.inverse(v):
        if name in ('ry','u1','cu1'):name+=f'({w.pop(0):.17e})'
        text.append(name+' '+','.join(f'q[{j}]' for j in w)+';')
    text.extend(f'measure q[{i}] -> c[{i}];' for i in range(n))
    s='\n'.join(text)+'\n'
    file=Path('demo/hellinger.qasm')
    if write:file.write_text(s)
    else:assert s==file.read_text()
    prob=abs(device.simulate(s))**2
    def root(z):return np.sqrt(model.filtered(g,model.amplitudes(g,np.bincount(z,minlength=g.M)),t)[0])
    H=np.linalg.norm(root(X)-root(Y))/np.sqrt(2)
    measured=np.sqrt(max(0.,1.-np.sqrt(prob[0])))
    assert abs(H-measured)<1e-12
    N=65536;n0=np.random.default_rng(1512081).binomial(N,prob[0])
    print('Classical H',H,'gate-law H',measured,'all-zero probability',prob[0])
    print('shots',N,'zero',n0,'other',N-n0,'plug-in H',np.sqrt(1-np.sqrt(n0/N)))
if __name__=='__main__':run()
