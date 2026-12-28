"""Rational certificate against arbitrary adaptive mixtures of heat-bridge kernels."""
from fractions import Fraction as Q
from math import sqrt
from pathlib import Path
import json
import numpy as np

B=8
M=B*B
N=64
R=8
def vec(**entries):
    out=[Q(0)]*B
    for k,v in entries.items():out[int(k[1:])]=Q(v)
    return out
def conv(u,v):
    return [sum(u[j]*v[(i-j)%B] for j in range(B)) for i in range(B)]
def sub(u,v):return [x-y for x,y in zip(u,v)]
def scale(a,u):return [a*t for t in u]
def sq(u):return conv(u,u)
def f(x):return (1-x)*(1-2*x)**2*(1-8*x+8*x*x)**2
def exact():
    # All amplitudes below are scaled by sqrt(2), so that all entries are rational.
    I=vec(i0=1)
    P=scale(Q(1,2*M),vec(i0=2,i3=1,i5=1))
    F=conv(sub(I,P),conv(sq(sub(I,scale(2,P))),sq(sub(I,scale(8,sub(P,sq(P)))))))
    V=conv(sub(I,F),vec(i0=1,i3=1))
    dc=Q(2,M)*f(Q(2,M))
    v=[dc+(V[j] if i==0 else 0) for i in range(B) for j in range(B)]
    s=sum(x*x for x in v)/2
    out=[x*x/(2*s) for x in v]
    assert sum(out)==1
    return s,out
def h_above(a,b,l):
    # Derived H lower bound squared is 1-sqrt(1-a-b+2 sqrt(ab)).
    # Compare to l using only exact rationals.
    assert 0<l<1
    v=(1-l*l)**2-1+a+b
    return v>0 and v*v>4*a*b
def check():
    s,q=exact()
    c=np.zeros((B,B),int);c[0,0]=c[0,3]=N//2
    z=np.fft.fftn(np.sqrt(c/N),norm='ortho')
    p=np.clip(abs(z)**2,0.,1.)
    g=np.zeros_like(p);nz=p>0
    g[nz]=1-(np.sin(R*np.arcsin(np.sqrt(p[nz])))/(R*np.sqrt(p[nz])))**2
    g[0,0]=1.
    y=abs(np.fft.ifftn(g*z,norm='ortho').ravel())**2
    assert abs(y.sum()-float(s))<1e-14
    assert np.max(abs(y/y.sum()-np.array(list(map(float,q)))))<1e-14
    results={'N':N,'occupied':[[0,0,32],[0,3,32]],'R':R,'grid':[B,B],'s':str(s),'s_numeric':float(s)}
    print('R=8, counts 32 each at (0,0), (0,3). Pre-amplification s',float(s))
    for key,e,l,tv in [('pure',Q(0),'0.1439295','0.0455459'),('T9',(1-s)**9,'0.1107313','0.0392468')]:
        out=[(1-e)*u+e/M for u in q]
        assert sum(out)==1
        b,a=out[1],out[5]
        assert b==out[2] and a==out[6] and a>b
        assert h_above(a,b,Q(l)) and a-b>Q(tv)
        gap=sqrt(1-sqrt(1-(sqrt(float(a))-sqrt(float(b)))**2))
        results[key]=dict(near=str(b),far=str(a),near_numeric=float(b),far_numeric=float(a),gap_H=gap,gap_TV=float(a-b),certified_H_above=l,certified_TV_above=tv)
        print(key,'near',float(b),'far',float(a),'TV lower',float(a-b),'H lower',gap,'certified H >',l,'and TV >',tv)
    return results
if __name__=='__main__':Path('values.json').write_text(json.dumps(check(),indent=2)+'\n')
