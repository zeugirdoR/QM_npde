"""Replay all three-sweep OpenQASM circuits with Python's standard library."""
import hashlib
import itertools
import json
import math
from pathlib import Path
import re
import sys

HERE = Path(__file__).resolve().parent
P0 = [1.55,.35,1.2,-.075,1.7]
THETA,STRENGTH = .015,.18
TOL = 1.e-11


def close(x,y):
    if len(x)!=len(y) or not all(math.isfinite(v) for v in [*x,*y]):
        raise ValueError("Incompatible or nonfinite distributions")
    err = max(abs(a-b) for a,b in zip(x,y))
    if err > TOL:
        raise ValueError(f"Maximum absolute error {err} exceeds {TOL}")
    return err


def mean(rows):
    return [math.fsum(col)/len(rows) for col in zip(*rows)]


def settings():
    options = {'off': []}
    for s in itertools.product('pm',repeat=3):
        options[''.join(s)]=[STRENGTH if sign=='p' else -STRENGTH for sign in s]
    return options


def summarize(rows):
    laws = {'off':rows['off']}
    laws['positive']=mean([v for k,v in rows.items() if k!='off' and k.count('m')%2==0])
    laws['negative']=mean([v for k,v in rows.items() if k!='off' and k.count('m')%2==1])
    laws['uniform']=mean([v for k,v in rows.items() if k!='off'])
    close(laws['uniform'],mean([laws['positive'],laws['negative']]))
    laws['odd']=[(x-y)/2 for x,y in zip(laws['positive'],laws['negative'])]
    close([math.fsum(laws['odd'])],[0.])
    return laws


def replay(text):
    lines = text.splitlines()
    if lines[:4] != ['OPENQASM 2.0;', 'include "qelib1.inc";','qreg q[7];','creg c[3];']:
        raise ValueError("Wrong program header")
    if lines[-3:] != [f'measure q[{k}] -> c[{k}];' for k in range(3)]:
        raise ValueError("Wrong final measurements")
    state = [1.] + [0.]*127
    ry,cx = 0,0
    pairs = [[(x,x+(1<<q)) for x in range(128) if not (x>>q)&1] for q in range(7)]
    for line in lines[4:-3]:
        rot = re.fullmatch(r'ry\(([^)]+)\) q\[([0-6])\];',line)
        if rot:
            theta = float(rot[1])/2
            co,si = math.cos(theta),math.sin(theta)
            for x,y in pairs[int(rot[2])]:
                state[x],state[y] = co*state[x]-si*state[y],si*state[x]+co*state[y]
            ry+=1
        else:
            gate = re.fullmatch(r'cx q\[([0-6])\],q\[([0-6])\];',line)
            if not gate or gate[1]==gate[2]:
                raise ValueError(f"Unexpected operation {line}")
            control = 1<<int(gate[1])
            for x,y in pairs[int(gate[2])]:
                if x & control:
                    state[x],state[y] = state[y],state[x]
            cx+=1
    A = [math.fsum(v*v for v in state[i::8]) for i in range(8)]
    B = [math.fsum(v*v for x,v in enumerate(state) if (x>>3)&7==i) for i in range(8)]
    close([math.fsum(A),math.fsum(B)],[1.,1.])
    close([math.sqrt(math.fsum(v*v for v in state[64:]))],[0.])
    return dict(A=A,B=B),dict(width=7,ry=ry,cx=cx,cx_equiv=cx)


def pooled_test(p,q):
    """Single-shot H and a necessary sample count for blind testing at 90%."""
    h2=math.fsum((math.sqrt(x)-math.sqrt(y))**2 for x,y in zip(p,q))/2
    return math.sqrt(h2),math.ceil(math.log(.36)/(2*math.log1p(-h2)))


def verify():
    manifest = json.loads((HERE/'manifest.json').read_text())
    if manifest['p0']!=P0 or manifest['theta']!=THETA or len(manifest['folds'])!=2:
        raise ValueError("Wrong parameter set or fold count")
    all_laws,errors,names = [],[],set()
    for fold,entry in enumerate(manifest['folds']):
        if set(entry['programs']) != set(settings()):
            raise ValueError("Incomplete or duplicated control set")
        measures = {'A':{},'B':{}}
        for group,program in entry['programs'].items():
            name = f'ho_{fold}_{group}.qasm'
            if program['file']!=name or program['angles']!=settings()[group]:
                raise ValueError("Unexpected filename or settings")
            names.add(name)
            raw = (HERE/name).read_bytes()
            if hashlib.sha256(raw).hexdigest()!=program['sha256']:
                raise ValueError(f"File checksum differs for {name}")
            laws,gates = replay(raw.decode('ascii'))
            if gates!=program['gates']:
                raise ValueError(f"Gate counts differ for {name}")
            for bank,p in laws.items():
                errors.append(close(p,program[bank]))
                errors.append(close(p,program['reference_'+bank]))
                errors.append(close(p,program['compiled_'+bank]))
                measures[bank][group]=p
        combined = {bank:summarize(rows) for bank,rows in measures.items()}
        for bank,rows in combined.items():
            for key,p in rows.items():
                errors.append(close(p,entry['laws'][bank][key]))
                if key in ('odd','uniform'):
                    errors.append(close(p,entry['path_expansion'][bank][key]))
        errors.append(close(combined['A']['off'],entry['unmodified_fit']))
        all_laws.append(combined)
    if names!={p.name for p in HERE.glob('*.qasm')}:
        raise ValueError("Unexpected QASM file set")
    print(f"Replayed {len(names)} programs, measuring A. B is a simulated diagnostic.")
    for bank in ('A','B'):
        for key in all_laws[0][bank]:
            p=mean([row[bank][key] for row in all_laws])
            errors.append(close(p,manifest['averaged_laws'][bank][key]))
            print(f"{bank} {key:>10}",' '.join(f'{x:.10f}' for x in p))
    print(f"Maximum absolute discrepancy vs saved, dense and path predictions {max(errors):.4g}")
    A=manifest['averaged_laws']['A']
    for name in ('negative','uniform','off'):
        h,bound=pooled_test(A['positive'],A[name])
        print(f"Pooled A, positive versus {name}. H = {h:.8g}. At least {bound:,} blind iid samples for 90% identification.")
    return max(errors)


if __name__ == '__main__':
    verify()
    if '--models' in sys.argv:
        sys.dont_write_bytecode = True
        import build
        build.run(False)
