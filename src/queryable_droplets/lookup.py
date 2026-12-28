"""Binary-grid reversible lookup of cached integer conditional probabilities.

Read all d local numerator registers using one computational-basis query.
The host multiplies the returned factors. No joint table, amplitude preparation
or conditioning on a lucky output is used.
"""
import re
import numpy as np

def export(m,bits,shots):
    if m.B!=2 or shots<2 or shots%2:raise ValueError('Use an even shot budget and one bit per coordinate.')
    if len(bits)!=len(m.factors) or any(x not in (0,1) for x in bits):raise ValueError('Need one input bit per coordinate.')
    d=len(bits);L=int(shots).bit_length();work=d;start=d+1
    lines=['OPENQASM 2.0;','include "qelib1.inc";',f'qreg q[{d+1+L}];',f'creg c[{d*L}];']
    def gate(op,*idx):lines.append(op+' '+','.join('q[%d]'%i for i in idx)+';')
    for j,x in enumerate(bits):
        if x:gate('x',j)
    for j,(key,t) in enumerate(m.factors):
        src=[j]
        if key=='sumdelta':src=list(range(j+1))
        if key=='delta':src=[j-1,j]
        for i in src:gate('cx',i,work)
        parent=None
        if key in ('previous','coarse'):parent=j-1
        if key.startswith('parent'):parent=int(key[6:])
        P=np.array([[.5,.5]]) if key=='flat' else t
        A=np.rint(P*shots).astype(int)
        if not np.allclose(A/shots,P,rtol=0,atol=1e-13):raise ValueError('Model incompatible with shot denominator.')
        for c in range(len(A)):
            for y in range(2):
                controls=[work] if parent is None else [parent,work]
                flip=([parent] if parent is not None and c==0 else [])+([work] if y==0 else [])
                for i in flip:gate('x',i)
                for r in range(L):
                    if (int(A[c,y])>>r)&1:gate('cx' if parent is None else 'ccx',*controls,start+r)
                for i in reversed(flip):gate('x',i)
        for i in reversed(src):gate('cx',i,work)
        for r in range(L):
            lines.append('measure q[%d] -> c[%d];'%(start+r,j*L+r))
            if j+1<d:gate('reset',start+r)
    return '\n'.join(lines)+'\n'

def interpret(program):
    # The lookup is a basis permutation on classical inputs.
    lines=program.splitlines()
    q=[0]*int(re.findall(r'\d+',lines[2])[0])
    out=[None]*int(re.findall(r'\d+',lines[3])[0])
    for line in lines[4:]:
        tag=line.split()[0];idx=list(map(int,re.findall(r'\[(\d+)\]',line)))
        if tag=='measure':out[idx[1]]=q[idx[0]]
        elif tag=='reset':q[idx[0]]=0
        elif tag in ('x','cx','ccx'):q[idx[-1]]^=int(all(q[i] for i in idx[:-1]))
        else:raise ValueError(tag)
    assert None not in out
    return sum(b<<j for j,b in enumerate(out))

def decode(word,d,shots):
    L=int(shots).bit_length();counts=[(word>>(j*L))&((1<<L)-1) for j in range(d)]
    return float(np.prod([2*k/shots for k in counts])),counts
