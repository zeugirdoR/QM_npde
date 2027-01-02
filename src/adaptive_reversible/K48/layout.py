"""Public layout helpers. Ranking rule copied from Q2b, with 14 non-touching lines."""
from typing import List,Dict
from qiskit import QuantumCircuit, ClassicalRegister
import numpy as np
import adaptive_magnifier as a
N_SCOUT_SETS=14
def choose_disjoint_lines(backend, n_lines: int = N_SCOUT_SETS) -> List[List[int]]:
    """Select n_lines 3-qubit lines a-b-c with smallest expected error, no two sharing or touching."""
    t = backend.target
    nb: Dict[int, set] = {}
    for a, b in t["cz"]:
        nb.setdefault(a, set()).add(b)
        nb.setdefault(b, set()).add(a)

    def cz_err(a: int, b: int) -> float:
        vals = []
        for pair in ((a, b), (b, a)):
            if pair in t["cz"]:
                props = t["cz"][pair]
                vals.append(float(props.error) if (props is not None and props.error is not None) else 1.0)
        return min(vals) if vals else 1.0

    def ro_err(q: int) -> float:
        props = t["measure"].get((q,))
        return float(props.error) if (props is not None and props.error is not None) else 1.0

    # Rank candidate 3-qubit lines by expected 38-CZ + 3-readout error
    ranked = sorted(
        (19.0 * cz_err(a, b) + 19.0 * cz_err(b, c) + ro_err(a) + ro_err(b) + ro_err(c), (a, b, c))
        for b in nb
        for a in nb[b]
        for c in nb[b]
        if a < c
    )

    # First collect top non-overlapping candidates, then filter to non-touching (buffer of >=1 edge)
    chosen: List[List[int]] = []
    forbidden: set = set()
    for _, line in ranked:
        if not (forbidden & set(line)):
            chosen.append(list(line))
            forbidden |= set(line).union(*(nb[q] for q in line))
            if len(chosen) == n_lines:
                return chosen
    sys.exit(f"Could not find {n_lines} non-touching 3-qubit lines on {backend.name}.")



def pack(main,lines,be,direct=None):
    nv=set(be.target['cz'])
    p=a.place_parallel_sets(main,lines if direct is None else lines[:4],be.num_qubits,nv)
    if direct is not None:
        r=a.place_parallel_sets(direct,lines[4:],be.num_qubits,nv)
        reg=ClassicalRegister(30,'direct')
        p.add_register(reg)
        p.compose(r,qubits=p.qubits,clbits=reg,inplace=True)
    # All readouts are terminal. Preserve each register and wire map.
    ms=[x for x in p.data if x.operation.name=='measure']
    p.data=[x for x in p.data if x.operation.name!='measure']+ms
    for inst in p.data:
        if inst.operation.name=='cz':
            assert tuple(p.find_bit(q).index for q in inst.qubits) in nv
    assert len(set(sum(lines,[])))==42
    for i,line in enumerate(lines):
        for line2 in lines[i+1:]:
            assert not any((q,r) in nv or (r,q) in nv for q in line for r in line2)
    return p

def make(stage,be,lines,src=None,fits=None):
    t=a.compile_symbolic_3q_templates(seed_transpiler=0)
    entries=[]; pubs=[]
    if stage=='scout':
        p=pack(t['scout_echo3'],lines,be)
        s=a.SourceSpec(a.PUBLIC_SCOUT_EDGE,a.PUBLIC_SCOUT_ALPHA,a.PUBLIC_SCOUT_THETA)
        m=a.source_param_binding(s,t['u_params'])|a.fit_param_binding(s.edge,s.alpha,s.theta,t['v_params'][s.edge])
        return [(p,a.pack_param_matrix(p,[m])[0])],[{'cz':p.count_ops()['cz']}]
    if stage=='pilot':
        p=pack(t['stage1'],lines,be,t['stage1'])
        assert p.count_ops()['cz']==56
        vals=a.pack_param_matrix(p,[a.source_param_binding(s,t['u_params']) for s in src])
        return [(p,vals)]*6,[{'kind':'pilot','idx':list(range(len(src))),'cz':56} for _ in range(6)]
    assert stage=='refine'
    cache={}
    for kind in a.STAGE2_ORDER:
        for e in a.EDGES:
            idx=[i for i,f in enumerate(fits) if a.parse_edge_name(f['edge'])==e]
            if not idx:continue
            if (e,kind) not in cache:
                p=pack(t['stage2'][e][kind],lines,be,t['stage1'])
                assert p.count_ops()['cz']==(4*(38 if e else 32)+40)
                binds=[a.source_param_binding(src[i],t['u_params'])|a.fit_param_binding(e,fits[i]['alpha'],fits[i]['theta'],t['v_params'][e]) for i in idx]
                cache[e,kind]=p,a.pack_param_matrix(p,binds)
            pubs.append(cache[e,kind]);entries.append({'idx':idx,'kind':kind,'fit_edge':a.edge_name(e),'cz':cache[e,kind][0].count_ops()['cz']})
    return pubs,entries
