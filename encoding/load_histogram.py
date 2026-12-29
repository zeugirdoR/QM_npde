"""Prepare empirical square-root amplitudes from ordinary multivariate data.

Python 3.10+ and NumPy. Standalone research example, with no network access.
    python3 load_histogram.py --check -o demo12.qasm
    python3 load_histogram.py data.csv --bits 3 -o state.qasm
Without a CSV, --check tests three seeded synthetic four-dimensional datasets
and -o exports the 65,536-row example at three bits per coordinate.
CSV input must be numeric and headerless. Scale each variable into [0,1)
before running. The first coordinate occupies the least significant bits.
This writes a measurement-ready *empirical* state, without smoothing.
The gate check uses an ideal simulator. No physical job is submitted.
"""
import argparse
from pathlib import Path
import numpy as np


def histogram(x, bits):
    x = np.asarray(x, dtype=float)
    if x.ndim != 2 or not x.size or bits < 1:
        raise ValueError("Expected a nonempty row matrix and a positive bit count")
    if not np.all(np.isfinite(x) & (x >= 0) & (x < 1)):
        raise ValueError("Scale all inputs to [0,1) before binning")
    m = x.shape[1] * bits
    if m > 20:
        raise ValueError("This dense example supports at most 20 address bits")
    cells = np.floor(x * (1 << bits)).astype(np.int64)
    addresses = cells @ (1 << (bits * np.arange(x.shape[1])))
    return np.bincount(addresses, minlength=1 << m)


def gates(counts):
    """Yield a complete Gray-code synthesis. Include zero-angle gates in counts."""
    c = np.asarray(counts, dtype=float)
    size = c.size
    if (c.ndim != 1 or size < 2 or size & (size-1) or not np.isfinite(c).all()
            or c.min() < 0 or c.sum() <= 0):
        raise ValueError("Expected a nonzero, nonnegative power-of-two histogram")
    m = size.bit_length() - 1
    for k in range(m):
        n = 1 << k
        target = m - k - 1
        left, right = c.reshape(n, 2, -1).sum(axis=2).T
        angles = 2 * np.arctan2(np.sqrt(right), np.sqrt(left))
        angles[left + right == 0] = 0
        # Walsh coefficients turn prefix angles into sign-modulated rotations.
        for i in range(k):
            v = angles.reshape(-1, 2, 1 << i)
            lo, hi = v[:, 0].copy(), v[:, 1].copy()
            v[:, 0], v[:, 1] = lo + hi, lo - hi
        for j in range(n):
            gray = j ^ (j >> 1)
            yield 'ry', angles[gray] / n, target
            if k:
                nxt = (j + 1) % n
                change = gray ^ (nxt ^ (nxt >> 1))
                yield 'cx', target + change.bit_length(), target


def export(counts, path):
    m = len(counts).bit_length() - 1
    with path.open('w', encoding='ascii') as f:
        f.write('OPENQASM 2.0;\ninclude "qelib1.inc";\n')
        f.write(f'qreg q[{m}];\ncreg c[{m}];\n')
        for gate, arg, target in gates(counts):
            if gate == 'ry':
                f.write(f'ry({arg:.17e}) q[{target}];\n')
            else:
                f.write(f'cx q[{arg}],q[{target}];\n')
        f.write('measure q -> c;\n')


def check(counts):
    """Explicit ideal gate simulation for small examples. Time is quadratic in M."""
    m = len(counts).bit_length() - 1
    if m > 12:
        raise ValueError("Use the explicit numerical gate check only for <=12 qubits")
    state = np.zeros(1 << m)
    state[0] = 1.
    ids = np.arange(state.size)
    ry = cx = 0
    for gate, arg, target in gates(counts):
        if gate == 'ry':
            ry += 1
            c, s = np.cos(arg/2), np.sin(arg/2)
            pair = state.reshape(-1, 2, 1 << target)
            left, right = pair[:, 0].copy(), pair[:, 1].copy()
            pair[:, 0], pair[:, 1] = c*left-s*right, s*left+c*right
        else:
            cx += 1
            state = state[ids ^ (((ids >> arg) & 1) << target)]
    error = np.max(np.abs(state - np.sqrt(counts / counts.sum())))
    if error > 1e-10 or (ry, cx) != (len(counts)-1, len(counts)-2):
        raise AssertionError((error, ry, cx))
    print(f'N={sum(counts)}   m={m}   Ry={ry}   CX={cx}   max amplitude error={error:.3g}')


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('csv', nargs='?', type=Path)
    cli.add_argument('--bits', type=int, default=3, help='bits per coordinate')
    cli.add_argument('-o', '--output', type=Path)
    cli.add_argument('--check', action='store_true')
    args = cli.parse_args()
    if args.csv is None:
        if not args.check:
            cli.error('Pass --check for built-in tests, or supply a CSV file')
        rng = np.random.default_rng(3719)
        for n in [256, 4096, 65536]:
            labels = rng.integers(0, 4096, n)
            x = (((labels[:, None] >> (3*np.arange(4))) & 7) + .5) / 8
            counts = histogram(x, 3)
            np.testing.assert_array_equal(counts, np.bincount(labels, minlength=4096))
            check(counts)
        if args.output:
            export(counts, args.output)
        return
    counts = histogram(np.loadtxt(args.csv, delimiter=',', ndmin=2), args.bits)
    if args.check:
        check(counts)
    if args.output:
        export(counts, args.output)
    elif not args.check:
        cli.error('Specify -o state.qasm or --check')


if __name__ == '__main__':
    main()
