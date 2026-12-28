"""Standard-library state-vector checks for the 4-coordinate conditional map."""
import hashlib
import itertools
import json
import math
from pathlib import Path
import re
import sys

HERE = Path(__file__).resolve().parent
PLUS = (3, 12)
MINUS = (1, 14)
PILOT = {3: 9/20, 12: 3/20, 1: 2/20, 14: 6/20}
ROWS = [0, 3, 12, 1]
D = 16
N = 9
def chi(k):
    return 1 - 2*(k.bit_count() % 2)

def close(a, b, tol=1e-13):
    if len(a) != len(b):
        raise ValueError("Inconsistent dimensions")
    err = max(abs(x-y) for x, y in zip(a, b))
    if not err <= tol:
        raise ValueError(f"Disagreement {err:.5g} exceeds {tol:.5g}")
    return err

def run(raw):
    """Replay the exact OpenQASM subset used here, including final bit routing."""
    text = [v.split('//')[0].strip() for v in raw.splitlines()]
    text = [v for v in text if v]
    if text[:4] != ['OPENQASM 2.0;', 'include "qelib1.inc";', 'qreg q[9];', 'creg out[4];']:
        raise ValueError("Unexpected registers or dialect")
    y = [1.0]+[0.0]*((1<<N)-1)
    counts = dict(h=0, x=0, z=0, cx=0, measure=0)
    routing = {}
    for line in text[4:]:
        key = re.fullmatch(r'measure q\[([0-8])\] -> out\[([0-3])\];', line)
        if key:
            qubit, out = map(int, key.groups())
            if out in routing:
                raise ValueError("Duplicate output")
            routing[out] = qubit
            counts['measure'] += 1
            continue
        if routing:
            raise ValueError("Instruction after measurement")
        key = re.fullmatch(r'(h|x|z|cx) q\[([0-8])\](?:,q\[([0-8])\])?;',line)
        if not key:
            raise ValueError(f"Unsupported operation {line}")
        name, i, j = key.groups()
        if (name=='cx') != (j is not None) or j == i:
            raise ValueError("Invalid gate arguments")
        control = (1<<int(i)) if j is not None else 0
        bit = 1 << int(j if j is not None else i)
        counts[name] += 1
        for a in range(1<<N):
            if (a & bit) or (control and not a & control):
                continue
            b = a | bit
            if name=='h':
                y[a], y[b] = (y[a]+y[b])/math.sqrt(2), (y[a]-y[b])/math.sqrt(2)
            elif name=='z':
                y[b] = -y[b]
            else:
                y[a], y[b] = y[b], y[a]
    if routing != {i:i+5 for i in range(4)}:
        raise ValueError("Only the output register should be measured")
    q = [0.0]*D
    for k, amp in enumerate(y):
        label = sum(((k>>j)&1)<<out for out,j in routing.items())
        q[label] += amp*amp
    close([sum(q)],[1.0])
    return q, counts

def theoretical(pilot, b):
    s = {h:sum(f for x,f in pilot.items() if chi(x)==h) for h in (1,-1)}
    return [pilot.get(x,0)*(1+chi(x)*b)/(2*s[chi(x)]) for x in range(D)]

def weighted(pilot, entries):
    b = sum(chi(x) for x in ROWS)/len(ROWS)
    qs = {k:[0.0]*D for k in ('coherent','dephased')}
    total = {k:0.0 for k in qs}
    peak = 0.0
    for (j, k, z, tag), (measured, counts) in entries.items():
        if chi(j)!=1 or chi(k)!=-1:
            raise ValueError("Wrong candidate parity")
        wanted = j if (z==1) != bool(tag) else k
        peak = max(peak, close(measured,[float(i==wanted) for i in range(D)]))
        if counts != dict(h=5,x=j.bit_count(),z=int(z<0)+tag,cx=7+(j^k).bit_count(),measure=4):
            raise ValueError("Incorrect gate inventory")
        weight = 1.
        for pos in (j,k):
            weight *= pilot[pos]/sum(p for x,p in pilot.items() if chi(x)==chi(pos))
        weight *= sum(chi(r)==z for r in ROWS)/len(ROWS)
        for case,w in [('coherent',weight*(tag==0)),('dephased',weight/2)]:
            total[case] += w
            for i,a in enumerate(measured):
                qs[case][i] += w*a
    for k in qs:
        peak = max(peak,close([total[k]], [1.0]),close(qs[k],theoretical(pilot,b if k=='coherent' else 0.0)))
    return qs, peak

def main(full=False):
    m = json.loads((HERE/'manifest.json').read_text())
    if m['training_rows']!=ROWS or m['pilot']!={str(k):v for k,v in PILOT.items()}:
        raise ValueError('Manifest differs from reference observations and pilot')
    entries = {}
    paths = set()
    for v in m['programs']:
        key = v['plus'],v['minus'],v['row_sign'],v['tag']
        if key in entries: raise ValueError("Repeated setting")
        name = f"p{key[0]:02d}_m{key[1]:02d}_{'pos' if key[2]>0 else 'neg'}_z{key[3]}.qasm"
        if v['file']!=name:raise ValueError('Unexpected file name')
        paths.add(name)
        raw = (HERE/name).read_bytes()
        if v['sha256']!=hashlib.sha256(raw).hexdigest():raise ValueError('File mismatch')
        q,counts = run(raw.decode('ascii'))
        if counts!=v['gates']:raise ValueError('Gate inventory disagrees with manifest')
        entries[key] = q,counts
    if set(entries)!=set(itertools.product(PLUS,MINUS,(1,-1),(0,1))) or paths!={p.name for p in HERE.glob('*.qasm')}:
        raise ValueError('Unexpected program set')
    qs,err=weighted(PILOT,entries)
    for k,x in qs.items():
        close(x,m['prediction'][k])
        print(k, {j:round(y,8) for j,y in enumerate(x) if y>1e-12})
    print('16 programs. Maximum probability error',err)
    print('TV between the two outcomes',sum(abs(a-b) for a,b in zip(*qs.values()))/2)
    if full:
        sys.dont_write_bytecode=True
        sys.path.insert(0,str(HERE))
        from build import program
        pilot={j:(j+1)/136 for j in range(D)}
        e={}
        for j,k,z,t in itertools.product(range(D),range(D),(1,-1),(0,1)):
            if chi(j)==1 and chi(k)==-1:e[j,k,z,t]=run(program(j,k,z,t))
        _,err=weighted(pilot,e)
        print('Additional strictly positive full-grid pilot. Programs generated in memory',len(e),'maximum probability error',err)
if __name__=='__main__': main('--full' in sys.argv)
