"""Cross-link OpenQASM replay with the experiment, including calibrated angles."""
from pair_test import *
from pair_gate import verify
import pair_gaussian
def check_programs():
    gdir=Path('pair_gate');db=json.loads((gdir/'verified.json').read_text())['programs']
    err=0.;ne=0
    for d in json.loads((gdir/'manifest.json').read_text()):
        p=np.array(db[d['file']]['probabilities']);phi=round(2*d['phi']/np.pi)
        g=Grid(d['m']//d['bits'],d['bits'])
        if d['edges'] and phi in [1,2] and not any(d['masks']+d['boundary']):
            q=Law(g,Spec('quantum',d['a'],d['u'],d['L'],phi)).conditional(d['x'],d['xp'])
            ne+=1
        else:
            q=pair_gaussian.dense(**{k:v for k,v in d.items() if k not in ('file','sha256')})
        err=max(err,max(abs(p-q)))
    rng=np.random.default_rng(843991)
    for n in ds.SIZES:
        X=rng.random((n,2));g=Grid(2,2)
        for k in ['echo','cs','full_echo']:
            for l in [True,False]:
                x,xp,w,program=shot_program(X,2,rng,k,l)
                prob,_,_=verify.physical(program,g.m)
                s,_=config(n,k)
                if l:s=Spec(**json.loads(Path('pair_budget_policy.json').read_text())[str(n)][k][0])
                q=Law(g,s).conditional(x,xp)
                err=max(err,np.max(abs(np.array(prob)-q)))
    assert err<2e-12
    print('Checked',len(db),'QASM fixtures including',ne,'direct comparisons to the compiled conditional simulator, plus 18 calibrated circuits. Maximum error',err)
def check_fits():
    nfits=0;err=0.
    for tag in ['main','fine']:
        records=json.loads(Path('pair_'+tag+'.json').read_text())
        for r in records[::97]:
            g,X,W=ds.data(r)
            for k in ['echo','cs','deph','cross']:
                for S in ([65536] if r['fine'] else [65536,None]):
                    _,q=estimate(X,g.bits,k,S,r['seed']+10201947,outcome_seed=r['seed']+801014909)
                    truth=r['res'][k if S is None else k+'_65536']
                    err=max(err,abs(truth-score(q,W.mean(0))));nfits+=1
    assert err<1e-9
    print(nfits,'full fits compared with saved Hellinger scores, error',err)
if __name__=='__main__':check_programs();check_fits()
