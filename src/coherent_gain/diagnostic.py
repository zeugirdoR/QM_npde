"""Post-benchmark sensitivity and posterior-vs-population checks. No device time is inferred."""
import json
from pathlib import Path
import numpy as np
from math import pi,cos,sin,sqrt
from tasks import SUITE,draw,quadrature
from roots import Grid
import engines,gain
def point(x,m,pulses):
    # Evaluate a signed probe at one cell with O(m + number of pulses)
    # word operations and O(m) space. No full list of amplitudes.
    alpha=[pi/4]*m
    for j,s,v in pulses:alpha[j]+=v*(-1 if (x&s).bit_count()%2 else 1)
    a=1.
    for j,u in enumerate(alpha):a*=sin(u) if (x>>j)&1 else cos(u)
    return a

def classical_check(d,probe):
    # Exhaustive tiny-grid check of the pointwise importance sampling identities.
    g=(d.counts+.5)/d.A
    t=gain.gamma_ratio(d.counts+.5)/gain.gamma_ratio(d.A)
    w=np.array([point(x,d.m,probe) for x in range(d.M)])
    oracle=engines.mean(d,probe)*d.scale
    assert np.max(abs(w-engines.state(d.m,probe)))<1.e-13
    xi=t*w/g
    assert abs(g@xi-oracle)<1.e-12
    bound=1+.5/d.A
    assert g@(xi*xi)<=bound+1.e-12
    print('Classical point check, mean, second moment, upper bound',g@xi,g@(xi*xi),bound)

def run():
    rows=json.loads(Path('trials.json').read_text())
    extra=[]
    for law,dim,b in SUITE:
        g=Grid(dim,b)
        quad=quadrature(law,g)
        a=quad.mean(axis=0)
        for r in rows:
            if r['law']!=law:continue
            seed=r['seed'];N=r['N']
            X=draw(law,g,N,np.random.default_rng(seed))
            tr,val,full=g.split(X);d=gain.Data(val)
            rec=dict(seed=seed,N=N,law=law)
            for L in (1024,8192):
                e=engines.Engine('phase',np.random.default_rng(seed+4),L)
                log=[]
                pulses=gain.train(g,X,e,log=log)
                psi=engines.state(g.m,pulses)
                h=float(np.sqrt(1-a@psi))
                if L==1024:assert abs(h-r['scores']['phase']['H'])<1.e-10
                stats=dict(H=h,loader_and_ref_ccx=e.ccx+e.calls*(2*g.m+1)*(L-1),scalars=e.calls,
                           decisions=len(log),ties=0,agree=0,kept=0,posterior_up=0,true_up=0,all_scrambles_up=0)
                if L==1024:
                    for step in log:
                        t=step['theta']; old=step['active']
                        prop=(step['j'],step['mask'],t)
                        p=gain.ordered(old+[prop])
                        delta=engines.state(g.m,p)-engines.state(g.m,old)
                        inc=float(a@delta)
                        post=float(np.cos(d.angles/2)[np.searchsorted(d.symbols,d.counts)]@delta*d.scale/sqrt(d.M))
                        stats['agree']+=int((post>0)==step['accepted'])
                        stats['ties']+=int(step['gain_estimate']==0)
                        if step['accepted']:
                            stats['kept']+=1;stats['posterior_up']+=int(post>0);stats['true_up']+=int(inc>0)
                            stats['all_scrambles_up']+=int(np.min(quad@delta)>0)
                    if law=='chain' and N==65536 and seed==10765536:
                        classical_check(d,gain.ordered(pulses+[(2,3,pi/2)]))
                else:
                    for key in ('ties','agree','kept','posterior_up','true_up','all_scrambles_up'):del stats[key]
                rec[str(L)]=stats
            extra.append(rec)
    assert len(extra)==len(rows)
    for L in ['1024','8192']:
        a=np.array([r[L]['H'] for r in extra])
        b=np.array([r['scores']['walsh']['H'] for r in rows])
        print('Phase size, mean H, wins vs Walsh, median Toffoli executions',L,a.mean(),sum(a<b),
            np.median([r[L]['loader_and_ref_ccx'] for r in extra]))
    print('Decision audit, 1024 phase values, validation only, before refit')
    for k in ('decisions','ties','agree','kept','posterior_up','true_up','all_scrambles_up'):
        print(k,sum(r['1024'][k] for r in extra))
    print('Phase 1024 means, 8192 means and exact scores')
    for law,dim,b in SUITE:
        for n in (4096,65536):
            sub=[r for r in extra if r['law']==law and r['N']==n]
            print(law,n,*[np.mean([r[str(L)]['H'] for r in sub]) for L in (1024,8192)],
                  np.mean([r['scores']['exact']['H'] for r in rows if r['law']==law and r['N']==n]))
    Path('sensitivity.json').write_text(json.dumps(extra,indent=1))
if __name__=='__main__':run()
