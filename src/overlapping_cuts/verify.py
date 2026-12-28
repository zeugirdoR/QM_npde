"""Exact integer rank checks, raw-state comparisons and gate-program predictions."""
from pathlib import Path
from itertools import product
import sys,json
import numpy as np
import overlap as o,truth,study,cut_gate,phase_gate
ROOT=np.array([1,1,1,2,2,1,3,4])
def det(x):
    """Fraction-free elimination, exact Python integers."""
    M=np.asarray(x,dtype=np.int64).astype(object);n=len(M);m=1;sign=1
    for i in range(n-1):
        if M[i,i]==0:
            k=next((k for k in range(i+1,n) if M[k,i]),None)
            if k is None:return 0
            M[[i,k]]=M[[k,i]];sign*=-1
        d=M[i,i]
        t=d*M[i+1:,i+1:]-np.outer(M[i+1:,i],M[i,i+1:])
        assert np.all(t%m==0);M[i+1:,i+1:]=t//m;m=d
    return int(sign*M[-1,-1])
def integer():
    v=ROOT;I=np.eye(8,dtype=int)
    # Build integer H_matrices from raw bit swaps on product states. No floating SVD.
    idx=np.arange(8);data=[]
    for mask in [3,6,5]:
        H=np.zeros_like(I)
        for i,j in product(idx,repeat=2):
            k=(i^j)&mask
            H[i^k,i]+=v[j]*v[j^k]
        data.append(H)
    A,B,C=data
    L=np.vstack([np.kron(M,I)-np.kron(I,M) for M in data])
    gram=L.T@L
    minor=det(gram[:-1,:-1])
    assert np.all(L@I.ravel()==0) and minor>0
    print('commutant rank 63 of 64, exact principal Gram minor',minor)
    print('commutator squared Frobenius',np.sum((A@B-B@A)**2),'over 37^4')
    G=np.vstack([v,A@v,B@v,C@v,B@A@v,C@A@v,A@B@v,B@B@A@v])
    d=det(G);dets=[det(37*I+i*A+j*B+i*j*C) for i,j in product((1,-1),repeat=2)]
    print('reachable vector det',d,'Walsh block determinants',dets)
    assert d==-1866240000 and dets==[120492933763072,1013600,4793600,4793600]
    return dict(minor=str(minor),vector_det=d,walsh=dets)
def raw(p,seq):
    x=np.sqrt(p);D=len(x);n=D.bit_length()-1;Y=np.outer(x,x).astype(complex)
    for mask,t in seq:
        if mask=='Z':Y+=np.expm1(-2j*t)*np.outer(Y@x,x)
        else:
            axes=np.arange(2*n)
            for j in range(n):
                if mask>>j&1:axes[n-1-j],axes[2*n-1-j]=axes[2*n-1-j],axes[n-1-j]
            Y=np.cos(t)*Y-1j*np.sin(t)*Y.reshape((2,)*(2*n)).transpose(axes).reshape(D,D)
    return np.sum(abs(Y)**2,1)
def check():
    rng=np.random.default_rng(441195)
    err=[];g=[];eg=[];repeated=[]
    for bits in [(1,1,1),(2,1,1),(1,2,1),(1,1,2),(2,2,1),(2,2,2),(3,3,3)]:
        m=sum(bits);D=1<<m
        for p in (rng.dirichlet(np.ones(D)),np.ones(D)/D,np.eye(1,D,0).ravel()):
            C=o.Cuts(p,bits);a,b=rng.uniform(-1.2,1.2,2)
            for order in [o.ORDER,o.ORDER[::-1]]:
                for n in [1,3]:
                    seq=C.seq(a,b,order*n);q=C.walk(a,b,order*n)
                    err.append(float(max(abs(q-raw(p,seq)))))
                    if n==3:repeated.append(err[-1])
                if m<=4:
                    for mode in ['none','return','mix','all']:
                        if mode=='none':y=C.walk(a,b,order)
                        elif mode=='return':y=C.recorded(a,order)
                        else:y=o.mix(C.word_table(order),*((a,b) if mode=='mix' else (np.pi/4,np.pi/4)))
                        text=cut_gate.compile_qasm(p,C.seq(a,b,order),mode)
                        g.append(float(abs(y-cut_gate.qasm_law(text)).max()))
                if m<=6:
                    for sgn in [(1,1,1),(1,-1,1)]:
                        text=phase_gate.compile_qasm(p,[(C.masks[i],v*a) for v,i in zip(sgn,order)])
                        eg.append(float(abs(C.phase(a,order,sgn)-phase_gate.qasm_law(text)).max()))
    print('dense versus four-vector trials',len(err),max(err),'repeat',max(repeated))
    print('serialized walk tests',len(g),max(g),'serialized phase tests',len(eg),max(eg))
    assert max(err+g+eg)<2e-12
    C=o.Cuts(ROOT**2/37,(1,1,1))
    for a in [.1,.05,.025,.0125]:
        w=o.w2(C.p,C.walk2(),a,.9)
        print('Taylor errors',a,'walk/a^3',max(abs(w-C.walk(a,.9)))/a**3,'phase/t^4',max(abs(C.phase(a)-C.p-a*a*C.phase2()))/a**4)
    # Full-angle return records and random sign controls account for all outcomes.
    assert max(abs(C.walk(.91,0.)-C.walk(.91,0.,o.ORDER[::-1])))<1e-13
    f=o.fit(truth.data('curve',o.many.Grid(2,2),96,33821),2)
    assert np.isclose(f.from_counts({'0000':4,'0001':6})[1],.6)
    assert np.allclose(f.query([[.05,.05],[.27,.05]],f.p),16*f.p[:2])
def examples(save):
    out={}
    def put(name,lib,text,expected,event):
        path=Path(name+'.qasm')
        if save:path.write_text(text)
        q=lib.qasm_law(path.read_text());err=max(abs(q-expected))
        assert err<2e-12 and max(abs(lib.qasm_law(text)-expected))<2e-12
        val=q[event].sum();inv=lib.inventory(text)
        out[name]=dict(frequency=float(val),law=q.tolist(),event=event,inventory=inv,error=float(err))
        print(name,inv['width'],inv['cx_equiv'],round(val,10),err)
    p=ROOT**2/37;C=o.Cuts(p,(1,1,1));event=[1,3,5,6]
    for order,nm in [(o.ORDER,'forward'),(o.ORDER[::-1],'reverse')]:
        for ss in product((1,-1),repeat=2):
            s=(1,)+ss
            text=phase_gate.compile_qasm(p,[(C.masks[i],2.*v) for i,v in zip(order,s)])
            put('phase_'+nm+'_'+''.join('p' if j==1 else 'm' for j in s),phase_gate,text,C.phase(2.,order,s),event)
        for mode in ('none','return','mix'):
            a,b=.9,-.8
            text=cut_gate.compile_qasm(p,C.seq(a,b,order),mode)
            y=C.walk(a,b,order) if mode=='none' else C.recorded(a,order) if mode=='return' else o.mix(C.word_table(order),a,b)
            put('walk_'+nm+'_'+mode,cut_gate,text,y,event)
    f=o.fit(truth.data('curve',o.many.Grid(2,2),96,33821),2);cfg=study.read('policy.json');a,b=cfg['walk']
    event=[0,5,10,15]
    for mode in ('none','return','mix','all'):
        put('fit_walk_'+mode,cut_gate,f.program(a,b,mode),f.law(a,b,mode),event)
    put('fit_phase',phase_gate,f.phase_program(cfg['phase']),f.cuts.phase(cfg['phase']),event)
    return dict(input=p.tolist(),fit_input=f.p.tolist(),programs=out)
if __name__=='__main__':
    save='--save' in sys.argv
    cert=integer();check();out=examples(save);out['certificate']=cert
    if save:Path('examples.json').write_text(json.dumps(out,indent=2))
    else:
        old=study.read('examples.json');assert old['certificate']==cert
        for k,v in out['programs'].items():assert max(abs(np.array(v['law'])-old['programs'][k]['law']))<1e-12
