"""Bounds on binomially averaged q error for the entire continuous square of pilot probabilities."""
from overlap import *
from scipy.stats import binom
def restricted(subdivisions,m):
    rows=[]
    for i in range(subdivisions):
        a,b=i/subdivisions,(i+1)/subdivisions
        for s in range(m+1):
            rows.append(np.convolve(binom.pmf(np.arange(s+1),s,b),binom.pmf(np.arange(m-s+1),m-s,a)))
    R=np.array(rows)
    assert np.min(R)>=0 and max(abs(R.sum(axis=1)-1))<1e-12
    return R
def run():
    R=restricted(32,16)
    grid=phase.binmass(np.linspace(0,1,101))
    rows=[]
    for case in json.loads(Path('overlap.json').read_text()):
        G=np.array(case['exact']);K=case['width'];D=case['depth']
        for key,item in case['metrics'].items():
            if key.startswith('mps'):H=np.array(item['approx'])
            elif key=='diag':H=np.eye(17)
            elif key=='product':H=np.cos(2*phase.DELTA)**(2*K)
            else:continue
            def diff(n):
                return .5*(H-G)*(np.sin(phase.T[:,None]+phase.gains(n)*phase.DELTA)**2-phase.IDX[:,None]/16)
            e=diff(16)
            lower=abs(grid@e@grid.T).max()
            upper=abs(R@e@R.T).max()
            joint=(R@abs(diff(1))@R.T).max()
            assert lower<=upper+1e-12 and upper<=joint+1e-12
            rows.append(dict(width=K,depth=D,method=key,lower16=lower,upper16=upper,upper_any=joint))
            print(K,D,key,'%.10g %.10g %.10g'%(lower,upper,joint))
    Path('bernstein.json').write_text(json.dumps(rows,indent=2))
if __name__=='__main__':run()
