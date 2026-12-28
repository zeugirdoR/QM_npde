"""Numerical rank of the 78-site readout map. Three pre-ordered examples."""
from pathlib import Path
import numpy as np,json,sys
from scipy.linalg import eigvalsh
import read_wide,study
def test(r):
    g,src,f,w=read_wide.fit_row(r)
    B=f.map
    v=np.linalg.norm(B,axis=1);idx=v>1e-13
    A=B[idx]/v[idx,None]
    spectrum=eigvalsh(A@A.T,check_finite=False)
    return dict(case=r['case'],seed=r['seed'],nonzero=int(idx.sum()),normalized_rank=int(sum(spectrum>1e-10)),low=float(spectrum[0]),high=float(spectrum[-1]),minscale=float(v[idx].min()))
if __name__=='__main__':
    w=study.read('wide_read.json')
    if '--read' in sys.argv:print(study.read('wide_rank.json'));sys.exit()
    rows=[test(next(r for r in w if r['case']==case)) for case in ('bend','sign12','joint')]
    print(rows)
    if '--save' in sys.argv:Path('wide_rank.json').write_text(json.dumps(rows))
    else:
        for r,z in zip(rows,study.read('wide_rank.json')):assert r['normalized_rank']==z['normalized_rank']
