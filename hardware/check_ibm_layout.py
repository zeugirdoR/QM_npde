"""Local-only IBM Runtime parameter preparation on FakeFez. Never opens an account."""
from benchmark import (FakeFez, make_data, encode, template, compile_for, ordered, payload,
                       SHOTS, check_route, resource)
from qiskit_ibm_runtime import SamplerV2

def main():
    xs,_,_=make_data()
    features=[encode(x,i==0) for i,x in enumerate(xs)]
    device=FakeFez()
    sampler=SamplerV2(mode=device,options={
        'execution':{'init_qubits':True, 'meas_type':'classified'},
        'twirling':{'enable_gates':False,'enable_measure':False},
        'dynamical_decoupling':{'enable':False}})
    q,a=template()
    isa=compile_for(q,device)
    print('Offline routing',device.name,resource(isa))
    for masked in (False,True):
        raw=payload(features,masked)
        vals=ordered(isa,a,raw)
        shots=1 if masked else SHOTS
        err=check_route(isa,q,a,[raw[0],raw[-1]])
        program,options=sampler.prepare([(isa,vals)],shots=shots)
        assert len(vals)*shots==1600 and program is not None
        print('Dephased' if masked else 'Coherent',len(vals),'bindings x',shots,'shots, max error',err)
    print('IBM Runtime prepared both layouts locally. No jobs submitted.')

if __name__=='__main__':main()
