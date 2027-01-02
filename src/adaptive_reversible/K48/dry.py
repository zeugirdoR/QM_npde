from qiskit_ibm_runtime.fake_provider import FakeKingston
from qiskit.primitives.containers.sampler_pub import SamplerPub
import numpy as np
from layout import choose_disjoint_lines,make,a
be=FakeKingston()
lines=choose_disjoint_lines(be,14)
print(lines)
s=a.draw_sealed_sources(np.random.default_rng(152),16,16,16)
fits=[dict(edge=a.edge_name(j.edge),alpha=[1.45,1.55,1.46],theta=.19 if j.edge else 0.) for j in s]
for stage in ('scout','pilot','refine'):
 pubs,entries=make(stage,be,lines,s,fits)
 for (c,v),en in zip(pubs,entries):
    pub=SamplerPub.coerce((c,v),shots=125)
    if stage=='scout':continue
    i=en['idx'][0]; e=a.parse_edge_name(fits[i]['edge'])
    q={p.name:x for p,x in zip(c.parameters,v[0])}
    assert list(x for name,x in q.items() if name.startswith('u'))==list(s[i].alpha)+[s[i].theta if s[i].edge==ed else 0. for ed in a.EDGES[1:]]
    assert pub.parameter_values.bind_all(c)[0]==c.assign_parameters(v[0])
    measures=[(c.find_bit(j.qubits[0]).index,c.find_bit(j.clbits[0]).index) for j in c.data if j.operation.name=='measure']
    assert sorted(measures)==sorted((idx,h) for h,idx in enumerate(sum(lines,[])))
 print(stage,len(pubs),set(j['cz'] for j in entries),[i.name for i in c.cregs])
