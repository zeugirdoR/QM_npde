"""Emit three concrete 24-qubit schedules from the calibrated coherent estimator."""
from ip import *
from ip_gate.build import circuit
def check():
    g=Grid(4,3)
    for n in (256,4096,65536):
        s,l=parameters(g,n,'multi')
        source=circuit(257,4,12,3,s.a,s.u,s.steps(g),s.phase())
        assert source.count('measure ')==12
        assert source.count('cx ')+source.count('cz ')==414
        out=Path('ip_gate')/('fitted_24q_n%d.qasm'%n)
        print(out,l,s)
        if '--save' in sys.argv:out.write_text(source)
        else:assert out.read_text()==source
if __name__=='__main__':check()
