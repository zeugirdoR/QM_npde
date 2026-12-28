"""Compile a complete three-dimensional fit and randomized phase controls."""
import sys,json
from pathlib import Path
import numpy as np
import dynamic as dy,dy_gates as gt,tp_gates as tg,dy_test as ev,signed as sg,study
from roots import Grid
def control(args,k):
    r,b,edges,beta,delta,L=args
    if k=='coherent':return gt.compile_qasm(*args)
    if k=='no_history':return gt.compile_qasm(r,b,edges,beta,0.,L)
    if k=='no_growth':return gt.compile_qasm(r,b,edges,0.,0.,0)
    D=len(r);m=D.bit_length()-1
    code=gt.compile_qasm(*args).splitlines()
    line=len(tg.compile_qasm(r,b,edges).splitlines())-m+2*len(gt._haar(r))
    # A fresh phase decision BEFORE the path circuit. A pi phase on the
    # nonzero part of A or B is implemented via a 2pi ancilla rotation.
    idx=0 if k=='flip_A' else m
    assert k in ('flip_A','flip_B')
    g=tg._mux(2*m,range(idx,idx+m),np.r_[0.,np.full(D-1,2*np.pi)])
    commands=[f'cx q[{a}],q[{c}];' if op=='cx' else f'ry({a:.17e}) q[{c}];' for op,a,c in g]
    return '\n'.join(code[:line]+commands+code[line:])+'\n'
def run(save):
    rng=np.random.default_rng(5911)
    X=rng.random((384,3));X[:,1]=(X[:,0]+.23*rng.normal(size=len(X)))%1.
    g=Grid(3,1);folds=sg.split(g,X);P=ev.policy()['net'];store={};worst=0.
    for j,v in enumerate(folds):
        args=dy.program(v,P);F,u,s,xi=dy.make(v,P)
        real={k:q[0] for k,q in dy.laws(F,u,s,xi,True).items()}
        real['no_history']=dy.predict(v,[P[0],P[1],0.,P[3]])
        real['coherent']=real['net'];real['flip_B']=2*real['residual']-real['net'];real['flip_A']=real['reverse']
        for k in ('coherent','flip_A','flip_B','no_history','no_growth'):
            path=Path('dy_fit_'+str(j)+'_'+k+'.qasm')
            text=control(args,k)
            if save:path.write_text(text)
            prob=gt.replay(path.read_text());ref=gt.replay(text)
            err=max(abs(prob-real[k]).max(),abs(ref-real[k]).max());worst=max(worst,err)
            assert err<1.e-11
            print(path,gt.inventory(text),'max absolute error',err)
            store[path.name]=dict(gates=gt.inventory(text),mass=prob.tolist())
    if save:Path('dy_fit.json').write_text(json.dumps(store,indent=2))
    ref=study.read('dy_fit.json')
    for k,v in store.items():
        assert v['gates']==ref[k]['gates']
        np.testing.assert_allclose(v['mass'],ref[k]['mass'],rtol=0,atol=1.e-11)
    print('Largest deviation',worst)
if __name__=='__main__':run('--save' in sys.argv)
