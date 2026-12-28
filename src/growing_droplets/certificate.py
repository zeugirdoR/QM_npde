"""Cut-rank certificates from the measured probability tables of the 16 paired fits."""
from pathlib import Path
import json
from math import ceil,sqrt
import numpy as np
import local,paired
from roots import Grid
EPS=(.01,.05,.10)
def certify(q,eps):
    K=int(round(np.sqrt(q.size)))
    diag=np.diag(q.reshape(K,K))
    affinity=float(np.sqrt(diag).sum()/sqrt(K))
    # Normalize roots as unit vectors. The angle between q and any candidate
    # is <= arccos(1-eps**2). Apply triangle inequality to the equality root.
    a=max(0.,affinity*(1-eps**2)-sqrt(max(0.,(1-affinity**2)*(2*eps**2-eps**4))))
    return dict(affinity=affinity,lower=max(1,int(ceil(K*a*a-1.e-10))))
def run():
    rows=json.loads(Path('paired.json').read_text())
    cert=[];data={}
    for r in rows:
        d=r['d'];g=Grid(d,2);X=paired.sample(d,r['seed']);ids=g.labels(X)
        stop=r['diag']['deep']['stop']
        _,p,seq,_=local.solve(g,ids,stop)
        assert abs(paired.H(p,paired.exact(g))-r['scores']['deep']['H'])<1.e-9
        K=1<<d
        data[str(r['seed'])]=np.stack([A for j,A in seq])
        values={str(e):certify(p,e) for e in EPS}
        cert.append(dict(d=d,seed=r['seed'],stop=stop,lower=values,
                exact_prob_rank=int(np.linalg.matrix_rank(p.reshape(K,K))),
                popH=r['scores']['deep']['H']))
    np.savez('pair_gates.npz',**data)
    Path('certificates.json').write_text(json.dumps(cert,indent=1))
    report(cert)
def report(cert):
    for d in sorted(set(c['d'] for c in cert)):
        z=[r for r in cert if r['d']==d]
        print('d',d,'exact probability ranks',[r['exact_prob_rank'] for r in z])
        for eps in EPS:
            print('H <=',eps,'certified minima',[r['lower'][str(eps)]['lower'] for r in z])
if __name__=='__main__':run()
