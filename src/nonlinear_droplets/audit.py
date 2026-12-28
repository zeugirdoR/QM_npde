from pathlib import Path
import numpy as np
import json,report,bench,extra,filter,check_gates,truth,fallback,potential
from roots import Grid
def run():
    check_gates.run(True);extra.checkcosts();fallback.check();potential.check()
    z=report.read();ext=json.loads(Path('extra.json').read_text())
    assert len(ext)==len(z)==256
    for r,e in zip(z,ext):
        assert r['seed']==e['seed']
        assert abs(e['stats']['S65536']-r['stats']['shots']['H'])<1.e-10
        assert abs(e['stats']['T9']-r['stats']['fixed']['H'])<1.e-10
        assert abs(r['gap'])<.000602 and r['j']==1
    for (law,n),cases in report.groups(z):
        r=cases[0];g=Grid(r['d'],r['bits'])
        W=truth.continuous_weights(law,g)
        y=bench.trial(law,g,n,r['seed'],W,1)
        for k in bench.KEYS:assert abs(y['stats'][k]['H']-r['stats'][k]['H'])<1.e-10
    p=np.linspace(0.,1.,1025);t=np.arcsin(np.sqrt(p[1:]))
    for R in (2,4,8,16,32,128,256):
        assert abs((1-filter.gain(p[1:],R))-(np.sin(R*t)/R/np.sqrt(p[1:]))**2).max()<1.e-11
        assert filter.gain(p,R)[0]==0
    print('PASS. Checked 17 gate programs, 256 paired trials and 80 independent model refits.')
if __name__=='__main__':run()
