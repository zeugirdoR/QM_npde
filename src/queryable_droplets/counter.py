"""One-pass, signed Fourier counter for a classical observation stream.

For an n-bit stream b, use w = ceil(log2(n+1)) qubits (one if empty).
Represent the frequency k in bit-reversed order.  The phase on |k> is
initially pi*n*k/2**w.  Each b contributes (2*b-1)*pi*k/2**w, so the final
phase is 2*pi*k*count/2**w.  A swap-free inverse QFT returns the integer
count, with c[0] least significant. All phase controls use classical bits.
The QASM is an unrolled record. Only the length, never the count, is
needed in advance. The state-vector interpreter is for small checks only.
"""
from math import pi, sqrt
from operator import index
import re
import numpy as np


def resources(n):
    """Logical operation counts before gate folding or native synthesis."""
    n = index(n)
    if n < 0:
        raise ValueError("Stream length must be nonnegative")
    w = max(1, n.bit_length())
    return dict(width=w, h=2*w, u1=(n+1)*w, cu1=w*(w-1)//2, measure=w,
                shots=1, data_phases=n*w, bias_phases=w)


def lines(bits, n=None):
    """Emit one line at a time. Supply n for streams without a length."""
    if n is None:
        n = len(bits)
    n = index(n)
    w = resources(n)['width']
    yield 'OPENQASM 2.0;'
    yield 'include "qelib1.inc";'
    yield f'qreg q[{w}];'
    yield f'creg c[{w}];'
    for j in range(w):
        yield f'h q[{j}];'
        # Exact reduction modulo 2*pi before converting to floating point.
        bias = pi * (n % (1 << (j+2))) / (1 << (j+1))
        yield f'u1({bias!r}) q[{j}];'
    seen = 0
    for bit in bits:
        if seen >= n:
            raise ValueError("Stream longer than declared length")
        b = index(bit)
        if b not in (0, 1):
            raise ValueError("Only 0 and 1 are observations")
        seen += 1
        for j in range(w):
            theta = (2*b-1) * pi / (1 << (j+1))
            yield f'u1({theta!r}) q[{j}];'
    if seen != n:
        raise ValueError("Stream shorter than declared length")
    for j in range(w):
        for k in range(j):
            theta = -pi / (1 << (j-k))
            yield f'cu1({theta!r}) q[{k}],q[{j}];'
        yield f'h q[{j}];'
    for j in range(w):
        yield f'measure q[{j}] -> c[{j}];'


def export(bits, n=None):
    """Return executable OpenQASM 2 text for a sized or length-declared stream."""
    return '\n'.join(lines(bits, n)) + '\n'


def simulate(program):
    """Interpret the serialized elementary gates and return count probabilities."""
    code = program.strip().splitlines()
    if code[:2] != ['OPENQASM 2.0;', 'include "qelib1.inc";']:
        raise ValueError("Missing OpenQASM header")
    w = int(re.fullmatch(r'qreg q\[(\d+)\];', code[2]).group(1))
    if code[3] != f'creg c[{w}];' or not 1 <= w <= 20:
        raise ValueError("Invalid or excessive test register size")
    state = np.zeros(1 << w, dtype=complex)
    state[0] = 1
    labels = np.arange(len(state))
    read = {}
    pair_masks = {}
    for line in code[4:]:
        if line.startswith('measure '):
            j, k = map(int, re.fullmatch(r'measure q\[(\d+)\] -> c\[(\d+)\];', line).groups())
            if k in read or j >= w or k >= w:
                raise ValueError("Invalid measurement")
            read[k] = j
            continue
        if read:
            raise ValueError("Only final measurements are supported")
        tag, wires = line[:-1].split()
        indices = tuple(map(int, re.findall(r'q\[(\d+)\]', wires)))
        j = indices[0]
        if tag == 'h':
            v = state.reshape(-1, 2, 1 << j)
            a, b = v[:, 0].copy(), v[:, 1].copy()
            v[:, 0], v[:, 1] = (a+b)/sqrt(2), (a-b)/sqrt(2)
        elif tag.startswith('u1('):
            state.reshape(-1, 2, 1 << j)[:, 1] *= np.exp(1j*float(tag[3:-1]))
        elif tag.startswith('cu1('):
            if indices not in pair_masks:
                mask = (1 << j) | (1 << indices[1])
                pair_masks[indices] = (labels & mask) == mask
            state[pair_masks[indices]] *= np.exp(1j*float(tag[4:-1]))
        else:
            raise ValueError(f"Unknown gate {tag}")
    if len(set(read.values())) != w:
        raise ValueError("Each qubit must be read exactly once")
    result = np.zeros_like(labels)
    for k, j in read.items():
        result |= ((labels >> j) & 1) << k
    return np.bincount(result, weights=abs(state)**2, minlength=len(state))


def check():
    rng = np.random.default_rng(71029)
    tested = 0
    worst = 0.
    worst_leak = 0.

    def check_one(stream):
        nonlocal tested, worst, worst_leak
        # An oracle used only here, after program generation and execution.
        n = len(stream)
        program = export(iter(stream), n)
        probs = simulate(program)
        target = sum(map(int, stream))
        info = resources(n)
        counts = dict.fromkeys(('h', 'u1', 'cu1', 'measure'), 0)
        for line in program.splitlines()[4:]:
            counts[line.split()[0].split('(')[0]] += 1
        assert all(info[key] == value for key, value in counts.items())
        assert len(probs) == 1 << info['width']
        assert probs.argmax() == target and abs(probs.sum()-1) < 2.e-11
        worst = max(worst, abs(1.-probs[target]))
        probs[target] = 0.
        worst_leak = max(worst_leak, float(probs.sum()))
        tested += 1

    for n in range(8):
        for word in range(1 << n):
            check_one([(word >> j) & 1 for j in range(n)])
    for n in (8, 9, 15, 16, 17, 31, 32, 63, 64, 127, 128, 255, 256, 513):
        for stream in ([0]*n, [1]*n, [i % 2 for i in range(n)], rng.integers(0, 2, n)):
            check_one(stream)
    for stream, n in (([0, 2], 2), ([1], 2), ([1, 0], 1), ([], -1)):
        try:
            export(stream, n)
        except ValueError:
            continue
        raise AssertionError("Invalid stream accepted")
    assert worst < 2.e-11 and worst_leak < 1.e-18
    print('Serialized Fourier counters checked', tested, 'maximum input length', 513)
    print('Worst |1-P(count)|', float(worst), 'maximum wrong-count mass', worst_leak)
    print('Logical resources for 4096 observations', resources(4096))


if __name__ == '__main__':
    check()
