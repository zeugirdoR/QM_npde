"""Compile real connected three-register rotations using clean work bits.

A pulse (a,p,q,u,v,t) is exp(t L_a ⊗ Q_u ⊗ Q_v), with the last two
factors on the two remaining banks in increasing index order.
L = p q.T - q p.T and Q_w = w w.T - I/D. The physical addresses
are measured together as integer A + D*B + D**2*C. No flags are read.
"""
from collections import Counter
import operator
import numpy as np
from pair_gates import _basis
from router_gates import prepare
from base import select_y
from chip import export

_ANGLE = frozenset(('ry','u1','cu1'))


class _Block:
    """Reusable library entry. Local single-bank blocks use wires 0..m-1."""
    def __init__(self, gates):
        self.gates = gates
        self.counts = Counter(x[0] for x in gates)
        self.size = 1 + max((max(x[2:] if x[0] in _ANGLE else x[1:])
                            for x in gates), default=-1)


class Program:
    """The inventory counts actual elementary gate applications after expansion."""
    def __init__(self, m, calls):
        self.measured = 3*m
        self.wires = self.measured
        self._calls = calls
        self._counts = Counter()
        for block, bank, dagger in calls:
            self._counts.update(block.counts)
            # Scratch wires begin above all three registers and are never remapped.
            self.wires = max(self.wires,block.size)

    def count(self):
        return sum(self._counts.values())

    def inventory(self):
        return dict(self._counts)

    def ops(self):
        """Iterate the gate sequence, without expanding all subroutines at once."""
        m = self.measured//3
        for block, bank, dagger in self._calls:
            gates = reversed(block.gates) if dagger else block.gates
            for op in gates:
                name = op[0]
                first = 2 if name in _ANGLE else 1
                if first == 2:
                    head = name, -op[1] if dagger else op[1]
                else:
                    head = (name,)
                if bank:
                    yield head + tuple(bank*m+j if j<m else j for j in op[first:])
                else:
                    yield head + op[first:]

    def qasm(self):
        """Generate OpenQASM 2 text. Prefer ops() for large programs."""
        return export(list(self.ops()),self.measured)


def _real(g,x):
    a = np.asarray(x)
    if a.size!=g.M or not np.isrealobj(a) or not np.isfinite(a).all():
        raise ValueError('Expected one finite real component per cell')
    return np.ascontiguousarray(a,dtype=np.float64).ravel()


def build(g,s,pulses):
    """Load three identical pilot roots, apply a pulse list, measure all addresses."""
    if min(g.bits,g.d)<1:
        raise ValueError('Expected a nonempty address register')
    s = _real(g,s)
    norm = np.linalg.norm(s)
    if not norm>0 or not np.isfinite(norm) or np.any(s<0):
        raise ValueError('Expected a nonnegative nonzero pilot root')
    if abs(norm-1)>1.e-14:
        s = s/norm
    m = g.m
    scratch = 3*m
    wires = [list(range(i*m,(i+1)*m)) for i in range(3)]
    cache = {}
    def loader(x):
        a = _real(g,x)
        key = ('load',a.tobytes())
        if key not in cache:
            n = np.linalg.norm(a)
            if abs(n-1.)>1.e-8:
                raise ValueError('Control vectors must be normalized')
            cache[key] = _Block(prepare(wires[0],a/n))
        return cache[key]
    def plane(p,q):
        a,b = _real(g,p),_real(g,q)
        key = ('basis',a.tobytes(),b.tobytes())
        if key not in cache:
            gates,orientation = _basis(g,wires[0],a,b,scratch)
            cache[key] = _Block(gates),orientation
        return cache[key]
    def rotation(actor,angle):
        key = ('turn',actor,angle)
        if key not in cache:
            R = wires[actor]
            U,V = (wires[i] for i in range(3) if i!=actor)
            gates = []
            # The four generators commute in this common basis.
            for active,c in ((U+V,1.),(U,-1./g.M),(V,-1./g.M),([],1./g.M**2)):
                controls = R[1:]+active
                theta = angle*c
                if controls:
                    gates.extend(select_y(controls,0,R[0],theta,scratch))
                elif theta:
                    gates.append(('ry',theta,R[0]))
            cache[key] = _Block(gates)
        return cache[key]

    # A pending basis change is the physical frame of the bank. Reuse it
    # exactly when two adjacent rotations use the same basis on a bank.
    init = loader(s)
    pending = [(init,False)]*3
    seq = []
    for a,p,q,u,v,t in pulses:
        a,t = operator.index(a),float(t)
        if a not in (0,1,2) or not np.isfinite(t):
            raise ValueError('Invalid actor or angle')
        if not t:
            continue
        B,orientation = plane(p,q)
        frames = [(loader(u),False),(loader(v),False)]
        frames.insert(a,(B,True))
        for i,(block,dagger) in enumerate(frames):
            if pending[i] != (block,dagger):
                old,was_inv = pending[i]
                seq.extend([(old,i,was_inv),(block,i,not dagger)])
                pending[i] = block,dagger
        seq.append((rotation(a,-2.*orientation*t),0,False))
    seq.extend((block,i,dagger) for i,(block,dagger) in enumerate(pending))
    return Program(m,seq)


def compile(g,s,pulses):
    """Serialize a small circuit with all final position addresses measured."""
    return build(g,s,pulses).qasm()
