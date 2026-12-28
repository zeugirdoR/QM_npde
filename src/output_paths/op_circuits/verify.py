"""Standalone ideal OpenQASM replay. Only the Python standard library is needed."""
import hashlib
import json
import math
from pathlib import Path
import re
import sys

HERE = Path(__file__).resolve().parent
TOL = 1.e-11
P0 = [1.55,.35,1.2,-.075,1.7]
THETA = .35


def close(x,y):
    if len(x)!=len(y):
        raise ValueError("Length mismatch")
    err = max(abs(a-b) for a,b in zip(x,y))
    if not math.isfinite(err) or err>TOL:
        raise ValueError(f"Maximum absolute error {err} exceeds {TOL}")
    return err


def mean(rows):
    return [math.fsum(col)/len(rows) for col in zip(*rows)]


def summarize(rows):
    """All listed averages are classical mixtures of complete shot distributions."""
    masks = [rows[f'addr_{j}'] for j in range(8)]
    return dict(net=masks[0],minus=rows['minus'],zero=rows['zero'],
                twirl=mean([masks[0],rows['minus']]),pinch=mean(masks))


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
    out = [math.fsum(v*v for v in state[i::8]) for i in range(8)]
    close([math.fsum(out)],[1.])
    close([math.sqrt(math.fsum(v*v for v in state[64:]))],[0.])
    return out,dict(width=7,ry=ry,cx=cx,cx_equiv=cx)


def verify():
    manifest = json.loads((HERE/'manifest.json').read_text())
    if manifest['p0'] != P0 or manifest['theta']!=THETA or len(manifest['folds'])!=2:
        raise ValueError("Unexpected policy or fold count")
    results,errors = [],[]
    wanted = {f'addr_{i}' for i in range(8)} | {'minus','zero'}
    names = set()
    for fold,entry in enumerate(manifest['folds']):
        if set(entry['programs']) != wanted:
            raise ValueError("Incomplete or duplicated control set")
        probabilities = {}
        for group,program in entry['programs'].items():
            name = f'fold_{fold}_{group}.qasm'
            if program['file']!=name:
                raise ValueError("Unexpected filename")
            names.add(name)
            raw = (HERE/name).read_bytes()
            if hashlib.sha256(raw).hexdigest() != program['sha256']:
                raise ValueError(f"File checksum differs for {name}")
            p,g = replay(raw.decode('ascii'))
            if g!=program['gates']:
                raise ValueError(f"Gate counts differ for {name}")
            errors.append(close(p,program['probabilities']))
            probabilities[group]=p
        laws = summarize(probabilities)
        for key,p in laws.items():
            errors.append(close(p,entry['laws'][key]))
            errors.append(close(p,entry['model_laws'][key]))
            errors.append(close(p,entry['dense_laws'][key]))
        errors.append(close(laws['net'],entry['sampler_law']))
        errors.append(close(laws['zero'],entry['unchanged_memory_law']))
        results.append(laws)
    if names!={p.name for p in HERE.glob('*.qasm')}:
        raise ValueError("Unexpected QASM file set")
    print(f"Replayed {len(names)} programs. Both folds retained every A outcome.")
    for key in results[0]:
        p=mean([row[key] for row in results])
        errors.append(close(p,manifest['averaged_laws'][key]))
        print(f"{key:>12}",' '.join(f"{x:.8f}" for x in p))
    print(f"Maximum absolute discrepancy vs saved laws and model predictions {max(errors):.4g}")
    return max(errors)


if __name__ == '__main__':
    verify()
    if '--models' in sys.argv:
        sys.dont_write_bytecode = True
        import build
        build.run(False)
