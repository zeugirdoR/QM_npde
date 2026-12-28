"""Coherent state-projector phases for a pair of Droplet address registers.

build() returns a tree of reusable gate sequences with shared subroutines.
Program.ops() expands it lazily in execution order. Program.qasm() generates
flat OpenQASM 2 and is intended for small grids only. No intermediate readout.
"""
from collections import Counter
import math
import operator
import numpy as np

from base import inverse, phase0
from router_gates import prepare, router_vector, increment
from pair_gates import _reflection
from chip import export


class _Block:
    """A block is a sequence of nested blocks, their adjoints, or elementary gates."""
    def __init__(self, *items, gates=None):
        self.items = items
        self.gates = gates
        if gates is not None:
            self.inventory = Counter(gate[0] for gate in gates)
            self.wires = 1 + max((max(gate[2:] if gate[0] in ('u1','cu1','ry')
                                       else gate[1:]) for gate in gates), default=-1)
        else:
            self.inventory = Counter()
            self.wires = 0
            for block, _ in items:
                self.inventory.update(block.inventory)
                self.wires = max(self.wires, block.wires)

    def ops(self, dagger=False):
        if self.gates is not None:
            yield from (inverse(self.gates) if dagger else self.gates)
        else:
            for block, adj in (reversed(self.items) if dagger else self.items):
                yield from block.ops(adj ^ dagger)


def _seq(*items):
    return _Block(*((x, False) if isinstance(x, _Block) else x for x in items))


def _inv(block):
    return block, True


class Program:
    def __init__(self, register_bits, body, readout):
        self.measured = register_bits
        self._body = body
        self._full = _seq(body, readout)
        self.wires = max(register_bits, self._full.wires)

    def inventory(self):
        return dict(self._full.inventory)

    def count(self):
        return sum(self._full.inventory.values())

    def ops(self):
        """Stream elementary operations before the terminal measurements."""
        return self._full.ops()

    def qasm(self):
        return export(list(self.ops()), self.measured)


def _root(g, x):
    x = np.asarray(x)
    if x.size != g.M or not np.isrealobj(x) or not np.isfinite(x).all() or x.min() < 0:
        raise ValueError('Expected one finite nonnegative real amplitude per cell')
    x = x.astype(float).ravel()
    norm = np.linalg.norm(x)
    if not norm > 0 or not np.isfinite(norm):
        raise ValueError('Expected a nonzero root')
    return x/norm


def build(g, s, b, eta=.125, rounds=2, frozen=False):
    """Prepare s tensor s and repeatedly update the reference projector.

    The anchor loader prepares normalized b tensor s. Both known input roots
    are normalized on entry. The first register is least significant. A
    returned word equals a + D*b_address. The physical position decoder uses
    coordinatewise subtraction modulo B, as in pair_gates.decode.
    """
    rounds = operator.index(rounds)
    if rounds < 0 or not math.isfinite(eta) or min(g.bits, g.d) < 1:
        raise ValueError('Expected a finite step, nonnegative rounds and a valid grid')
    s, b = _root(g, s), _root(g, b)
    U, V = list(range(g.m)), list(range(g.m, 2*g.m))
    all_bits, work = U+V, 2*g.m

    def leaf(ops):
        return _Block(gates=ops)

    def phase(angle):
        return leaf(phase0(all_bits, angle, work))

    load_b = leaf(prepare(V, s))
    init = _seq(leaf(prepare(U, s)), load_b)
    anchor = _seq(leaf(prepare(U, b)), load_b)
    router = leaf(_reflection(V, router_vector(s), work))
    state = init
    if rounds == 0 or eta == 0:
        return Program(work, state, router)

    # Coordinate 0 is least significant. T_h adds h to BOTH registers.
    shifts = [leaf([])]
    for j in range(g.d):
        sl = slice(j*g.bits, (j+1)*g.bits)
        inc = increment(U[sl], work) + increment(V[sl], work)
        shifts.extend([leaf(inverse(inc)), leaf(inc)])
    minus, flip = phase(-math.pi/2), phase(math.pi)
    angles = [eta/2] + [-eta/(4*g.d)] * (2*g.d)
    anchor_phases = [_seq(_inv(anchor), phase(theta), anchor) for theta in angles]
    for _ in range(rounds):
        ref = init if frozen else state
        # Phase the state with the same reference for this entire round.
        v_minus = _seq(_inv(ref), minus, ref)
        v_flip = _seq(_inv(ref), flip, ref)
        # The +/- pair of shifted projectors is exact. In its middle the
        # opposite quarter-phase and the adjoint combine to a pi phase.
        # V_minus applied immediately to its own preparation reduces to
        # a single input phase followed by that preparation.
        layers = [minus, state] if state is ref else [state, v_minus]
        for h, (T, phase_anchor) in enumerate(zip(shifts, anchor_phases)):
            if h:
                layers.extend([_inv(T), v_minus])
            layers.extend([phase_anchor, v_flip, _inv(phase_anchor), v_minus, T])
        state = _seq(*layers)
    return Program(work, state, router)


def compile(g, s, b, eta=.125, rounds=2, frozen=False):
    """Flat OpenQASM 2 for a small circuit with both position registers measured."""
    return build(g, s, b, eta, rounds, frozen).qasm()
