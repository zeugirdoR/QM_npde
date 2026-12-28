"""Independent exact risk propagation and gate verification for persistent coherent search."""
from itertools import combinations
import numpy as np, json, math
from pathlib import Path
import gates,device,search
from collections import Counter

def branch(D,r,t):
    if r==0:return 0.
    if r==D:return 1.
    return math.sin((2*t+1)*math.asin(math.sqrt(r/D)))**2

def sizes(D,s,L=4):
    # Conditional on size, all subsets are equiprobable.
    v=np.zeros(L+1);v[0]=1.
    for t in gates.schedule(D,L):
        w=np.zeros_like(v)
        for j,a in enumerate(v):
            if a==0:continue
            p=branch(D,s-j,t)
            w[j]+=a*(1-p);w[j+1]+=a*p
        v=w
    assert abs(v.sum()-1)<1e-12
    return v
def replay(rows,lim,name,save):
    n,d=rows.shape;r=d-1;D=1<<r;w=(2*n).bit_length();L=1<<w;size=r+1+2*w
    ops=gates.memory(rows,lim);file=Path('demo')/(name+'.qasm')
    if save:file.write_text(ops)
    assert file.read_text()==ops
    ans,state=device.simulate(file.read_text(),sparse=True)
    assert all(i>>(size*4)==0 for i in state)
    S=np.array([(1j**(rows@search.direction(i,d)%4)).sum() for i in range(D)])
    strong=set(np.where(np.rint(abs(S)**2)>=lim)[0]);tc=gates.schedule(D)
    expect={};bylen=np.zeros(5)
    def visit(a,used,k,P):
        if P==0:return
        if a==4:
            expect[k]=P;bylen[len(used)]+=P
            return
        rest=strong-used;v=branch(D,len(rest),tc[a])
        for b in range(D):
            hit=b in rest
            f=v/len(rest) if hit else (1-v)/(D-len(rest))
            digit=b+D*(int(hit)+2*(int(S[b].real)%L+L*(int(S[b].imag)%L)))
            visit(a+1,used|{b} if hit else used,k+(digit<<(size*a)),P*f)
    visit(0,set(),0,1.)
    assert np.allclose(bylen,sizes(D,len(strong)),atol=1e-12,rtol=0)
    e=max(abs(ans.get(k,0)-expect.get(k,0)) for k in set(ans)|set(expect))
    assert e<2e-11
    nqubits=int(ops.splitlines()[2].split('[')[1].split(']')[0])
    counts=Counter(l.split('(')[0].split(' ')[0] for l in ops.splitlines()[4:-4*size])
    print(name,nqubits,'qubits',sum(counts.values()),'ops, marked',sorted(strong),'max err',e,
          'P(# found)',bylen,flush=True)
    return dict(name=name,rows=rows.tolist(),limit=lim,qubits=nqubits,measured=4*size,ops=dict(counts),
                marks=list(map(int,sorted(strong))),max_error=e,coverage=bylen.tolist(),even=int(((rows.sum(1)%2)==0).sum()))
def check(save):
    records=[]
    # Four distinct signs. Cases with 1, 2 and 4 strong directions and one with none.
    for i in range(4):
        x=np.array([[0,a,b] for a in (0,1) for b in (0,1)]*2)
        x[:,0]=(-x[:,1]-x[:,2])%4
        if i==1:
            x[4:,1]=0;x[4:,0]=(-x[4:,2])%4
        if i==2:x[:]=0
        if i==3:x[:,0]=(x[:,0]+np.arange(8)%4)%4
        limit=[32,15,32,65][i]
        records.append(replay(x,limit,'memory_'+str(i),save))
    if save:Path('demo/memory.json').write_text(json.dumps(records,indent=1))
    for d in (6,10,12,18,20):
        D=1<<(d-1);t=gates.schedule(D)
        print('d',d,'iterations',t,'row scans',sum(2*k+1 for k in t),'P(all 1/2/3/4)',
              [sizes(D,s)[s] for s in range(1,5)])
if __name__=='__main__':
    import sys
    check('--save' in sys.argv)
