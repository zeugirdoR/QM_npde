"""Executable 2D rows-to-QASM example and a larger-pulse diagnostic."""
from pathlib import Path
import json,numpy as np
from count_study import g,inputs
from roots import Grid
import live as l, live_gates as gates,device,gate_check
from pair_gates import decode
import sectors as st
def run():
    X=inputs(0,128,3802042+128)
    s,b,_,_=st.pilots(g,X)
    expected=l.fit(g,X)
    def callback(program,L):
        code=program.qasm()
        Path('live_fit.qasm').write_text(code)
        p,state=device.simulate(code)
        assert max(state)<g.M**2
        ids=decode(g,np.arange(g.M**2))
        q=np.bincount(ids,weights=p,minlength=g.M)
        print('Observation fit',program.wires,'wires',program.count(),'gates',L,'shots')
        print('Pilot and target roots',s,l.norm(b))
        print('Predicted masses',expected,'error',max(abs(q-expected)))
        assert max(abs(q-expected))<1.e-10
        n=np.random.default_rng(3470509).multinomial(L,p/p.sum())
        offered=np.zeros(g.M,dtype=int);np.add.at(offered,ids,n)
        assert offered.sum()==L
        print('Full histogram',offered)
        return offered
    l.fit(g,X,backend=callback)
    print('Diagnostic with stronger pulses')
    out=[]
    for frozen,name in [(False,'live_strong'),(True,'live_strong_frozen')]:
        a,v=[7,2,5,1],[2,4,1,8]
        y,err=gate_check.trial(g,a,v,1.,2,frozen,name)
        assert np.max(abs(l.law(g,l.norm(np.array(a)),l.norm(np.array(v)),eta=1.,frozen=frozen)-y))<1.e-10
        out.append(y)
    print('TV',abs(out[0]-out[1]).sum()/2,'cell differences',out[0]-out[1])
if __name__=='__main__':run()
