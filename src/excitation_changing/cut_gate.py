"""Overlapping exchanges, OpenQASM 2 and an independent small verifier.

The first copy occupies the least significant m bits. For a positive
integer mask, exchange each bit selected by that mask between copies.
'Z' reflects the second copy about its initial state. The pulse convention
is exp(-i a R). Every output from the first copy contributes to the law.
"""
from collections import Counter
from operator import index
import re
import numpy as np


def _prepare(p):
    """Little-endian loading of nonnegative amplitudes via Gray-code Ry."""
    m = len(p).bit_length()-1
    gates = []
    for j in reversed(range(m)):
        v = p.reshape(-1, 2, 1 << j).sum(axis=2)
        y = 2*np.arctan2(np.sqrt(v[:, 1]), np.sqrt(v[:, 0]))
        n = len(y)
        stride = 1
        while stride < n:
            h = y.reshape(-1, 2*stride)
            a, b = h[:, :stride].copy(), h[:, stride:].copy()
            h[:, :stride], h[:, stride:] = a+b, a-b
            stride *= 2
        y /= n
        for i in range(n):
            gray = i ^ (i >> 1)
            gates.append(('ry', float(y[gray]), j))
            if n > 1:
                nxt = (i+1) % n
                bit = (gray ^ nxt ^ (nxt >> 1)).bit_length()-1
                gates.append(('cx', j+1+bit, j))
    return gates


def _inverse(gates):
    return [(name, -args[0], *args[1:]) if name in ('ry','rz')
            else (name, *args) for name, *args in reversed(gates)]


def ops(p, seq, record='none'):
    """Pre-measurement tuples, in chronological order.

    Each pair in seq specifies a bit mask or 'Z', then an angle in radians.
    The low bit of each copy is selected by mask 1. A mask of 5 exchanges
    bits 0 and 2. 'none' retains coherence, 'return' records only Z signs,
    'all' records every sign and 'mix' chooses between I and R with weights
    cos²a and sin²a. No measurement is needed until the final readout.
    """
    p = np.asarray(p)
    if (p.ndim != 1 or len(p) < 4 or len(p) & (len(p)-1)
            or not np.isrealobj(p) or not np.all(np.isfinite(p))
            or p.min() < 0 or abs(p.sum()-1) > 1e-9):
        raise ValueError('Expected normalized nonnegative vector of size 2^m, m >= 2')
    m = len(p).bit_length()-1
    if record not in ('none','all','mix','return'):
        raise ValueError('Unknown recording mode')
    def label(r):
        if isinstance(r, str) and r == 'Z':
            return 'Z'
        if isinstance(r, (int, np.integer)) and not isinstance(r, bool):
            mask = index(r)
            if 0 < mask < 1 << m:
                return mask
        raise ValueError('Expected a nonempty bit mask within the address or Z')
    seq = [(label(r), float(a)) for r,a in seq]
    if not all(np.isfinite(a) for r,a in seq):
        raise ValueError('Pulse angles must be finite')
    # Prefixes for an m-bit test of CD. These ancillas are always cleaned.
    nw = m-2 if any(r=='Z' for r,a in seq) else 0
    flag = 2*m+nw
    prep = _prepare(p.astype(float))
    cd = [(name, v, i+m) if name=='ry' else (name, v+m, i+m)
          for name,v,i in prep]
    gates = prep+cd

    # For each selected pair one XOR before and one after the sign label
    # suffice, since the exchanges use disjoint wires within each mask.
    def exchange(mask):
        bits = [b for b in range(m) if (mask >> b) & 1]
        wrap = [('cx', b+m, b) for b in bits]
        def core(wire):
            return [('ccx', wire, b, b+m) for b in bits]
        return wrap, core

    # Inverse preparation, flip zeros to ones and compute the AND of m-1
    # bits. Conjugate the final Toffoli by H to implement controlled phase.
    # Z(flag) changes I-2|X><X| into 2|X><X|-I in the active branch.
    start_z = _inverse(cd)+[('x',j) for j in range(m,2*m)]
    prefix = m
    for i in range(nw):
        start_z.append(('ccx',prefix,m+1+i,2*m+i))
        prefix = 2*m+i
    start_z.append(('h',2*m-1))
    def core_z(wire):
        return [('z',wire),('ccx',wire,prefix,2*m-1)]

    next_record = flag+1
    def emit(wrap,core,a,step):
        nonlocal next_record
        gates.extend(wrap)
        if record=='mix':
            # A new qubit is the whole branch record. Never unprepare it.
            coin = flag+step
            gates.append(('ry',2*a,coin))
            gates.extend(core(coin))
        else:
            label = [('h',flag)]+core(flag)+[('h',flag)]
            gates.extend(label)
            gates.append(('rz',2*a,flag))
            if record=='all' or (record=='return' and seq[step][0]=='Z'):
                gates.append(('cx',flag,next_record))
                next_record += 1
            gates.extend(_inverse(label))
        gates.extend(_inverse(wrap))

    for step,(r,a) in enumerate(seq):
        if r=='Z':
            emit(start_z,core_z,a,step)
        else:
            wrap,core = exchange(r)
            emit(wrap,core,a,step)
    return gates


def compile_qasm(p, seq, record='none'):
    """Compile a little-endian address measurement using qelib1 gates."""
    gates = ops(p,seq,record)
    m = len(p).bit_length()-1
    width = 1+max(max(g[2:] if g[0] in ('ry','rz') else g[1:]) for g in gates)
    lines = ['OPENQASM 2.0;', 'include "qelib1.inc";',
             f'qreg q[{width}];', f'creg c[{m}];']
    for name,*args in gates:
        if name in ('ry','rz'):
            name += f'({args.pop(0):.17e})'
        lines.append(name+' '+','.join(f'q[{a}]' for a in args)+';')
    lines.extend(f'measure q[{i}] -> c[{i}];' for i in range(m))
    return '\n'.join(lines)+'\n'


def inventory(qasm):
    """Gate counts excluding readout. Each Toffoli counts as six CNOTs."""
    lines = qasm.splitlines()
    width = int(re.fullmatch(r'qreg q\[(\d+)\];',lines[2]).group(1))
    m = int(re.fullmatch(r'creg c\[(\d+)\];',lines[3]).group(1))
    counts = Counter(x.split()[0].split('(')[0] for x in lines[4:-m])
    return dict(counts,width=width,cx_equiv=counts['cx']+6*counts['ccx'])


def qasm_law(qasm):
    """Simulate emitted gates, reducing idle ancillas without selecting them.

    The factor V represents the state as V V†. Wires above the two data
    registers are allocated at first use and traced at last use. An SVD
    removes numerical null columns only. There is no call to an analytical
    law, operator-level pulse generator, or fitted model in this verifier.
    """
    lines = qasm.splitlines()
    if lines[:2] != ['OPENQASM 2.0;', 'include "qelib1.inc";']:
        raise ValueError('Unsupported header')
    width = int(re.fullmatch(r'qreg q\[(\d+)\];',lines[2]).group(1))
    m = int(re.fullmatch(r'creg c\[(\d+)\];',lines[3]).group(1))
    if lines[-m:] != [f'measure q[{i}] -> c[{i}];' for i in range(m)]:
        raise ValueError('Unexpected readout')
    if m<2 or m>5 or width<2*m:
        raise ValueError('Gate simulation is for 2 through 5 bits per copy')
    parsed = []
    last = {}
    for j,line in enumerate(lines[4:-m]):
        gate,wires = line[:-1].split()
        bits = [int(re.fullmatch(r'q\[(\d+)\]',w).group(1)) for w in wires.split(',')]
        if len(set(bits))!=len(bits) or max(bits)>=width:
            raise ValueError('Invalid wires')
        for w in bits:
            last[w]=j
        parsed.append((gate,bits))
    if set(last)!=set(range(width)):
        raise ValueError('This simulator expects all declared wires to be used')
    active = list(range(2*m))
    V = np.zeros((1<<(2*m),1),complex)
    V[0,0] = 1.
    for j,(gate,bits) in enumerate(parsed):
        for w in bits:
            if w not in active:
                if len(active)>=16:
                    raise ValueError('More than 16 simultaneously active wires')
                V = np.vstack((V,np.zeros_like(V)))
                active.append(w)
        loc = [active.index(w) for w in bits]
        rows = np.arange(len(V))
        bit = 1<<loc[-1]
        if gate in ('x','cx','ccx') and len(loc)==len(gate):
            mask = sum(1<<q for q in loc[:-1])
            use = rows[(rows&mask)==mask]
            V[use] = V[use^bit]
        elif len(loc)==1:
            z = rows[(rows&bit)==0]
            o = z|bit
            if gate=='z':
                V[o] *= -1
            elif gate=='h':
                u,v=V[z],V[o]
                V[z],V[o]=(u+v)/np.sqrt(2.),(u-v)/np.sqrt(2.)
            else:
                name,t = re.fullmatch(r'(ry|rz)\(([^)]+)\)',gate).groups()
                a = float(t)/2
                if name=='rz':
                    V[z] *= np.exp(-1j*a)
                    V[o] *= np.exp(1j*a)
                else:
                    u,v=V[z],V[o]
                    c,s=np.cos(a),np.sin(a)
                    V[z],V[o]=c*u-s*v,s*u+c*v
        else:
            raise ValueError('Unexpected gate or controls')
        for w in bits:
            if w<2*m or last[w]!=j: continue
            pos=active.index(w)
            z=np.arange(len(V))
            z=z[(z&(1<<pos))==0]
            V=np.hstack((V[z],V[z|(1<<pos)]))
            active.remove(w)
            if V.shape[1]>16:
                A,s,_=np.linalg.svd(V,full_matrices=False)
                keep=s>2e-14
                V=A[:,keep]*s[keep]
    law=(abs(V)**2).sum(axis=1).reshape(-1,1<<m).sum(axis=0)
    if len(active)!=2*m or abs(law.sum()-1)>1e-10:
        raise ArithmeticError('Gate simulation normalization failed')
    return law
