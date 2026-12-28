"""Physical OpenQASM replay checked against a separate path-sum calculation."""
from collections import Counter
from math import cos, sin, fsum, sqrt, isfinite, pi
from cmath import exp
from pathlib import Path
import hashlib
import json
import re
import sys

HERE = Path(__file__).resolve().parent


def require(ok, detail):
    if not ok:
        raise ValueError(detail)


def error(u, v):
    require(len(u) == len(v), 'Vector lengths disagree')
    return max(abs(a-b) for a, b in zip(u, v))


def csum(it):
    vals = list(it)
    return complex(fsum(x.real for x in vals), fsum(x.imag for x in vals))


def physical(qasm, m):
    """Simulate every physical amplitude. No subspace assumption enters this routine."""
    n, D = 2*m, 1 << m
    N = D*D
    state = [0.]*N
    state[0] = 1.
    lines = qasm.splitlines()
    require(lines[:4] == ['OPENQASM 2.0;', 'include "qelib1.inc";',
                          f'qreg q[{n}];', f'creg c[{m}];'], 'Bad header')
    require(lines[-m:] == [f'measure q[{j}] -> c[{j}];' for j in range(m)], 'Wrong readout')
    counts = Counter()
    for line in lines[4:-m]:
        cmd = re.fullmatch(r'(cx|cz) q\[(\d+)\],q\[(\d+)\];', line)
        if cmd:
            tag, i, j = cmd.groups()
            require(int(i) != int(j) and max(int(i), int(j)) < n, 'Invalid two-qubit operation')
            c, b = 1 << int(i), 1 << int(j)
            if tag == 'cx':
                for h in range(0, N, b*2):
                    for k in range(h, h+b):
                        if k & c:
                            state[k], state[k+b] = state[k+b], state[k]
            else:
                for h in range(b, N, b*2):
                    for k in range(h, h+b):
                        if k & c:
                            state[k] = -state[k]
        else:
            cmd = re.fullmatch(r'(x|z|ry|u1)(?:\(([-+0-9.eE]+)\))? q\[(\d+)\];', line)
            require(cmd is not None, 'Unknown instruction '+line)
            tag, t, i = cmd.groups()
            require(int(i) < n and (t is not None) == (tag in ('ry', 'u1')), 'Invalid single-qubit operation')
            b = 1 << int(i)
            if tag in ('z', 'u1'):
                factor = -1 if tag == 'z' else exp(1j*float(t))
                for h in range(b, N, 2*b):
                    for k in range(h, h+b):
                        state[k] *= factor
            elif tag == 'x':
                for h in range(0, N, 2*b):
                    for k in range(h, h+b):
                        state[k], state[k+b] = state[k+b], state[k]
            else:
                require(isfinite(float(t)), 'Non-finite angle')
                c, s = cos(float(t)/2), sin(float(t)/2)
                for h in range(0, N, 2*b):
                    for k in range(h, h+b):
                        u, v = state[k], state[k+b]
                        state[k], state[k+b] = c*u-s*v, s*u+c*v
        counts[tag] += 1
    # Sum over every B. Amplitude outside any expected sector still counts.
    q = [fsum(abs(v)**2 for v in state[y::D]) for y in range(D)]
    return q, state, counts


def logical(x, xp, m, bits=1, a=.55, u=1., L=1, masks=None, edges=True, boundary=None, phi=pi):
    """Independent sum over complete row labels, forming each matrix by direct products."""
    masks = masks if masks is not None else [0]*L
    boundary = boundary if boundary is not None else [0]*(L-1)
    delta = x ^ xp
    support = [y for y in range(1 << m) if (y ^ x) & ~delta == 0]
    active = [j for j in range(m) if (delta >> j) & 1]
    v = [float(y == x) for y in support]
    for ell in range(L):
        angle = {j: a*(1+.35*sin(ell*(1+j)))/2.**(u*(j % bits)) for j in active}
        R = []
        for z in support:
            row = []
            for y in support:
                weight = 1.
                for j in active:
                    if ((z ^ y) >> j) & 1:
                        weight *= sin(angle[j]) * (1. if (z >> j) & 1 else -1.)
                    else:
                        weight *= cos(angle[j])
                row.append(weight)
            R.append(row)
        midpoint = []
        for z, row in zip(support, R):
            sign = (z & masks[ell]).bit_count()
            k = (z & (z >> 1)).bit_count() if edges else 0
            phase = (-1.)**k if phi == pi else exp(1j*phi*k)
            midpoint.append((-1.)**sign * phase * csum(h*w for h, w in zip(row, v)))
        v = [csum(R[i][j]*h for i, h in enumerate(midpoint)) for j in range(len(v))]
        if ell < L-1:
            v = [h*(-1.)**(z & boundary[ell]).bit_count() for h, z in zip(v, support)]
    amplitudes = [0.]*(1 << m)
    for z, h in zip(support, v):
        amplitudes[z] = h
    return [abs(p)**2 for p in amplitudes], amplitudes


def fully_dephased(x, xp, m, bits=1, a=.55, u=1., L=1, **unused):
    """Classical independent exchanges for complete dephasing between all mixing steps."""
    flips = []
    for j in range(m):
        parity = 1.
        if (x ^ xp) >> j & 1:
            for ell in range(L):
                theta = a*(1+.35*sin(ell*(j+1)))/2.**(u*(j % bits))
                parity *= cos(2*theta)**2
        flips.append(.5*(1-parity))
    out = []
    for y in range(1 << m):
        q = 1.
        for j, f in enumerate(flips):
            q *= f if (y ^ x) >> j & 1 else (1-f)
        out.append(q)
    return out


def validate(cfg, qasm):
    args = {k: v for k, v in cfg.items() if k not in ('file', 'sha256')}
    expected, amp = logical(**args)
    x, xp, m, L = (cfg[k] for k in ['x', 'xp', 'm', 'L'])
    D = 1 << m
    p, h, counts = physical(qasm, m)
    leakage = fsum(abs(val)**2 for i, val in enumerate(h)
                   if (i % D) ^ (i // D) != x ^ xp or ((i % D) ^ x) & ~(x ^ xp))
    # One allowed B for each possible A in this row pair's occupation sector.
    got = [h[y+D*(y ^ x ^ xp)] if (y ^ x) & ~(x ^ xp) == 0 else 0. for y in range(D)]
    num = (m-1)*L*int(cfg['edges'])
    general = num if cfg['phi'] != pi else 0
    wanted = Counter(x=x.bit_count()+xp.bit_count(), ry=4*m*L, cx=8*m*L+2*general,
                     cz=num-general, u1=3*general,
                     z=sum(v.bit_count() for v in cfg['masks'] + cfg['boundary']))
    require(counts == wanted, 'Gate counts disagree')
    diff = max(abs(fsum(p)-1), error(got, amp), error(p, expected), leakage)
    require(diff < 2e-12, 'Primitive gates disagree with the logical sum')
    if (not cfg['edges'] and not any(cfg['masks'])) or not cfg['a'] or x == xp:
        require(abs(p[x]-1) < 2e-12, 'Identity check failed')
    return dict(probabilities=p, amplitudes=[z.real for z in got], imag=[z.imag for z in got],
                counts=dict(counts), leakage=leakage,
                max_error=diff)


def covariance(p, i, j):
    avg = lambda mask: fsum(v for y, v in enumerate(p) if y & mask == mask)
    return avg((1 << i) | (1 << j))-avg(1 << i)*avg(1 << j)


def main(save=False):
    rows = json.loads((HERE/'manifest.json').read_text())
    programs = {}
    require(len(rows) == len(set(v['file'] for v in rows)), 'Duplicate fixture name')
    for cfg in rows:
        code = (HERE/cfg['file']).read_bytes()
        require(hashlib.sha256(code).hexdigest() == cfg['sha256'], 'Fixture hash mismatch')
        programs[cfg['file']] = validate(cfg, code.decode('ascii'))
    ps = [programs[f'm4_00_15_mask{k:02}.qasm']['probabilities'] for k in range(16)]
    mean = [fsum(col)/16 for col in zip(*ps)]
    deph = fully_dephased(0, 15, 4)
    require(error(mean, deph) < 2e-12, 'Exact random-mask average disagrees with the flip law')
    p = ps[0]
    signed = [u-v for u, v in zip(p, deph)]
    pairs = [(i, j) for i in range(4) for j in range(i+1, 4)]
    i, j = max(pairs, key=lambda t: abs(covariance(p, *t)))
    witness = dict(x=0, xp=15, m=4, bits=1, a=.55, u=1., L=1,
                   coherent=p, midpoint_dephased=deph, mask_average=mean,
                   mask_error=error(mean, deph),
                   tv=.5*fsum(abs(t) for t in signed),
                   H=sqrt(.5*fsum((sqrt(t)-sqrt(s))**2 for t, s in zip(p, deph))),
                   most_enhanced=signed.index(max(signed)), most_suppressed=signed.index(min(signed)),
                   cov_bits=[i, j], coherent_cov=covariance(p, i, j),
                   dephased_cov=covariance(deph, i, j))
    require(witness['tv'] > .05 and abs(witness['coherent_cov']) > .005, 'Interference witness failed')
    require(abs(witness['dephased_cov']) < 1e-14, 'Independent control acquired covariance')
    half = [programs[f'm4_00_15_half_mask{k:02}.qasm']['probabilities'] for k in range(16)]
    half_mean = [fsum(col)/16 for col in zip(*half)]
    require(error(half_mean, deph) < 2e-12, 'General phase dephasing failed')
    require(error(half[0], p) > .01, 'General phase did not modify the answer')
    part = dict(phi=pi/2, coherent=half[0], mask_average=half_mean,
                tv=fsum(abs(v-w) for v, w in zip(half[0], deph))/2, mask_error=error(half_mean, deph),
                H=sqrt(.5*fsum((sqrt(t)-sqrt(s))**2 for t, s in zip(half[0], deph))))
    # Average over all four ordered input pairs from a two-point empirical law.
    names = ['m4_00_00_s1', 'm4_00_15_mask00', 'm4_15_00_s1', 'm4_15_15_s1']
    measured = [programs[key+'.qasm']['probabilities'] for key in names]
    classical = [fully_dephased(i, j, 4) for i in [0, 15] for j in [0, 15]]
    q = [fsum(col)/4 for col in zip(*measured)]
    f = [fsum(col)/4 for col in zip(*classical)]
    raw = [.5*int(y in [0, 15]) for y in range(16)]
    def tv(t, s):
        return fsum(abs(a-b) for a, b in zip(t, s))*.5
    def means(t):
        return [fsum(v for y, v in enumerate(t) if (y >> j) & 1) for j in range(4)]
    # B is determined by the measured A and the input XOR, without a B measurement.
    B = [fsum(measured[i][y ^ delta] for i, delta in enumerate([0, 15, 15, 0]))/4
         for y in range(16)]
    both = [(a+b)/2 for a, b in zip(q, B)]
    example = dict(coherent=q, dephased=f, empirical=raw, tv_empirical=tv(q, raw),
                   tv_dephased=tv(q, f), A_means=means(q), dephased_means=means(f),
                   AB_average_means=means(both), AB_average_tv_dephased=tv(both, f))
    require(error(means(both), means(raw)) < 2e-12, 'Row-average conservation failed')
    require(tv(q, f) > .1 and tv(q, raw) > .3, 'Two-observation witness disappeared')
    results = dict(programs=programs, witness=witness, half_phase=part, iid_pair=example)
    path = HERE/'verified.json'
    if save:
        path.write_text(json.dumps(results, indent=1)+'\n')
    else:
        ref = json.loads(path.read_text())
        require(set(programs) == set(ref['programs']), 'Fixture list changed')
        for filename, r in programs.items():
            before = ref['programs'][filename]
            for key in ['amplitudes', 'imag', 'probabilities']:
                require(error(before[key], r[key]) < 2e-12, 'Changed '+filename)
            require(before['counts'] == r['counts'], 'Changed gate counts')
        for k in ['tv', 'H', 'coherent_cov', 'dephased_cov']:
            require(abs(ref['witness'][k] - witness[k]) < 2e-12, 'Changed witness')
        for key in ['coherent', 'dephased', 'A_means', 'AB_average_means']:
            require(error(example[key], ref['iid_pair'][key]) < 2e-12, 'Changed pair witness')
    print(len(rows), 'programs. Maximum discrepancy', max(v['max_error'] for v in programs.values()),
          'maximum leakage', max(v['leakage'] for v in programs.values()))
    print('Max discrepancy between uniform mask average and dephased kernel', witness['mask_error'])
    print('TV', witness['tv'], 'H', witness['H'])
    print('Half phase TV', part['tv'], 'H', part['H'], 'dephased error', part['mask_error'])
    print('A-bit covariance for', (i, j), 'coherent', witness['coherent_cov'], 'dephased', witness['dephased_cov'])
    print('Independent row example. TV to input', tv(q, raw), 'TV to dephased', tv(q, f))
    print('A marginals', means(q), 'row-averaged marginals', means(both))
    for y in [witness['most_enhanced'], witness['most_suppressed']]:
        print('Outcome', y, 'coherent', p[y], 'dephased', deph[y], 'difference', signed[y])


if __name__ == '__main__':
    main('--save' in sys.argv)
