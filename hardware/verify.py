"""Independently rescore the saved measurements without any IBM access."""
from benchmark import (np, Path, sys, json, ROOT, SHOTS, hashlib, make_data, encode,
                       hybrid, SIGNS, means, matching, RULE, score, decode_z)

def check_dephasing(f,p):
    # Full population propagation on 128 states, independent of the seven-mean recursion.
    prob=np.prod((1+SIGNS*f)/2.,axis=1)
    swap=np.sin(RULE.g)**2
    idx=np.arange(128)
    for layer in range(9):
        for i,j in matching(7,layer%3):
            other=idx ^ ((((idx>>i)^(idx>>j))&1)*((1<<i)|(1<<j)))
            prob=(1.-swap)*prob+swap*prob[other]
    assert np.allclose(prob@SIGNS,means(f,p,True),atol=1e-12,rtol=0)

def verify(path):
    r=json.loads(Path(path).read_text())
    xs,truth,names=make_data()
    assert len(xs)==len(names)==25
    assert r['inputs']==names
    assert hashlib.sha256(np.array(xs,dtype='<f8').tobytes()).hexdigest()==r['data_sha256']
    assert np.allclose(np.array(r['true_mass'][1:]),truth[1:],rtol=0,atol=1e-14)
    methods=r['methods']
    fts=[encode(x,i==0) for i,x in enumerate(xs)]
    for i,(f,p,s) in enumerate(fts):
        check_dephasing(f,p)
        for dephased,key in [(False,'exact_coherent'),(True,'exact_dephased')]:
            z=means(f,p,dephased)
            assert abs(z.sum()-f.sum())<1e-12
            assert np.max(abs(decode_z(s,z)-methods[key]['masses'][i]))<1e-12
    for k,m in methods.items():
        if 'words' in m:
            w=np.array(m['words'])
            assert w.shape==(len(xs),SHOTS) and 0<=w.min()<=w.max()<128
            for row,(_,_,s),mass in zip(w,fts,m['masses']):
                hist={format(j,'07b'):int(n) for j,n in enumerate(np.bincount(row)) if n}
                assert np.max(abs(hybrid.decode(s,hist)-mass))<1.e-12
            assert abs(sum(v for key,v in m['seconds'].items() if key!='total')-m['seconds']['total'])<1e-8
        if 'batch_seconds_repeats' in m:
            assert m['seconds']['total']==np.median(m['batch_seconds_repeats'])
        assert m['H'][0] is None
        affinity=np.sum(np.sqrt(np.array(m['masses'][1:])*np.array(truth[1:])),axis=1)
        assert np.max(abs(1-affinity-np.array(m['H'][1:])**2))<1e-13
        assert abs(m['mean_H']-np.mean(m['H'][1:]))<1e-13
    key='ibm_coherent' if 'ibm_coherent' in methods else 'aer_coherent'
    pairs=score(methods,truth,names,key)
    for k,d in pairs.items():
        for field,v in d.items():
            assert np.allclose(v,r['coherent_minus_other'][k][field],rtol=0,atol=1e-12)
    print('Verified',r['mode'],'| 25 fits per method | 24 population scores | all shots and paired intervals')

if __name__=='__main__':
    verify(sys.argv[1] if len(sys.argv)>1 else ROOT/'results/offline.json')
