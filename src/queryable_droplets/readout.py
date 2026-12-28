"""Finite-readout sensitivity and the actual cost of replaying each input."""
from pathlib import Path
import json,numpy as np
import bench,truth,report,droplet
from roots import Grid
def run():
    out=[]
    for (law,n),group in report.groups(report.read()):
        r0=group[0]
        g=Grid(r0['d'],r0['bits'])
        if n==4096:
            W=truth.continuous_weights(law,g)
            points=bench.cells(g)
        for r in group[::8]:
            X=truth.data(law,g,n,r['seed'])
            q=dict(seed=r['seed'],hist=r['stats']['hist']['H'],grid=r['stats']['grid']['H'],steps={})
            for S in [64,256,1024,4096,16384,65536]:
                m=droplet.fit(X,g.bits,'shots',S,r['seed']+35)
                H=truth.assess(m.pdf(points)/g.M,W)['H']
                if S==4096:assert abs(r['stats']['shots']['H']-H)<1e-11
                q['steps'][str(S)]=dict(H=H,shots=m.resources['splits']*S,
                    cx=4*m.resources['collisions']*S)
            out.append(q)
    Path('readout.json').write_text(json.dumps(out,indent=1))
    summarize(out)
def summarize(out):
    print('Paired samples',len(out),'ideal',np.mean([r['hist'] for r in out]),'grid',np.mean([r['grid'] for r in out]))
    for k in out[0]['steps']:
        vals=[r['steps'][k] for r in out]
        print(k,'mean H',np.mean([v['H'] for v in vals]),'median shots',np.median([v['shots'] for v in vals]),'median CX',np.median([v['cx'] for v in vals]))
if __name__=='__main__':run()
