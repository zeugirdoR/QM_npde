"""Recreate trial risks and circuit distributions from the saved sources and seeds."""
import sys,json,numpy as np
from pathlib import Path
from roots import Grid
import report,bench,truth,verify,memory,search,coverage
def main():
    verify.run()
    memory.check(False)
    search.check()
    import decode,holdout
    decode.verify()
    a=report.read();err=0.;margins=[]
    for (law,n),sub in report.groups(a):
        r=sub[0];g=Grid(r['d'],r['bits']);w=truth.continuous_weights(law,g)
        x=bench.cells(g)
        for u in sub:
            X=truth.data(law,g,n,u['seed'])
            for key in bench.KEYS:
                model,stats=bench.fit(key,g,X,u['seed'])
                q=model.pdf(x)/g.M
                h=truth.assess(q,w)['H']
                err=max(err,abs(h-u['stats'][key]['H']))
                if key=='coherent':
                    margins.append(stats['margin'])
                    for k in ('s','kept','margin'):
                        assert abs(u['stats'][key][k]-stats[k])<1e-10
    assert err<1e-9
    print('verified',len(a)*len(bench.KEYS),'H scores, max difference',err,'minimum magnitude margin',min(margins))
    A=json.loads(Path('search.json').read_text());B=json.loads(Path('coverage.json').read_text())
    assert len(B)==128 and len(A['single'])==96 and len(A['multi'])==32
    for x,y in zip(A['single']+A['multi'],B):
        assert x['seed']==y['seed']
        if y['d']==10:
            v,_,one=coverage.small(y['seed']);u=search.multi(y['seed'])
            for k in ('sampler','model_H','classical','s','W'):assert abs(u[k]-x[k])<1e-11
        else:
            v,_,one=coverage.single(y['d'],y['seed'])
            assert x['hit'] and x['s']==1
        assert np.max(abs(np.array(y['four'])-v))<1e-11 and np.max(abs(np.array(y['one'])-one))<1e-11
    print('verified 128 joint search risks, complete branch distributions on 13 gate examples and Walsh identities')
    h=json.loads(Path('holdout.json').read_text())
    assert len(h)==144 and len(set(r['seed'] for r in h))==144
    for r in h:
        y=holdout.run(r['s'],r['seed'])
        assert r['true']==y['true'] and r['marks']==y['marks']
        assert np.max(abs(np.array(y['four'])-r['four']))<1e-11
        assert abs(y['one']-r['one'])<1e-11
    print('verified 144 new random-phase cases')
if __name__=='__main__':main()
