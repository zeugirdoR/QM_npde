"""Outward interval certificates for the protected-DC Fejér estimator at R=8.
All decisions use integer arithmetic. Floats appear only in the printed summaries.
"""
from math import isqrt

S=10**42
N=53293
def ceildiv(n,d):return -((-n)//d)
class Box:
    def __init__(self,x,y=None):
        if isinstance(x,Box):self.l,self.h=x.l,x.h
        elif y is None:
            assert isinstance(x,int)
            self.l=self.h=x*S
        else:self.l,self.h=x,y
        assert self.l<=self.h
    def __neg__(self):return Box(-self.h,-self.l)
    def __add__(self,y):
        y=Box(y);return Box(self.l+y.l,self.h+y.h)
    __radd__=__add__
    def __sub__(self,y):return self+(-Box(y))
    def __rsub__(self,y):return Box(y)+(-self)
    def __mul__(self,y):
        y=Box(y);products=[a*b for a in (self.l,self.h) for b in (y.l,y.h)]
        return Box(min(products)//S,ceildiv(max(products),S))
    __rmul__=__mul__
    def __truediv__(self,y):
        y=Box(y)
        assert y.l>0
        return self*Box(S*S//y.h,ceildiv(S*S,y.l))
    def __pow__(self,k):
        assert k>=0
        z=Box(1);a=self
        while k:
            if k%2:z=z*a
            a=a*a;k//=2
        return z
    def sqrt(self):
        assert self.l>=0
        return Box(isqrt(self.l*S),isqrt(self.h*S)+1)
    def __repr__(self):return f'[{self.l/S:.15g},{self.h/S:.15g}]'
def maximum(a,b):return Box(max(a.l,b.l),max(a.h,b.h))
def W(p):return (1-p)*(1-2*p)**2*(1-8*p+8*p**2)**2
def witness(t):
    d=t*t+11
    u=W((3-t)**2/(4*d))
    v=W((1+t)**2/(4*d))
    h=4*t+2*(3-t)*u-(1+t)*v
    s=((5+t)**2+2*(3-t)**2*(1-u)**2+(1+t)**2*(1-v)**2)/(4*d)
    assert 0<s.l<=s.h<S
    q=h*h/(16*d*s)
    e=(1-s)**9
    # Enclose the ideal law and all unconditional variants with T>=9.
    p=Box((q*(1-e)).l,(q+e/4).h)
    return h,s,q,p
def count(k):
    assert k>0 and (N-k)%11==0
    return (Box(11*k)/(N-k)).sqrt()
def threshold(test):
    """Largest error on a 10^-13 mesh for which the triangle inequalities are impossible."""
    L,U=0,10**13
    if not test(Box(0)):return 0
    while U>L+1:
        m=(L+U)//2
        if test(Box(m)/10**13):L=m
        else:U=m
    return L
def lower(k1,k2=0,D=None,m=None):
    k0=75
    t0,t1=count(k0),count(k1)
    q0,q1=witness(t0)[3],witness(t1)[3]
    if D:
        ratio=(t1/t0)**D
        def check(ep,H):
            a,b,c=q0,q1,ratio
            if H:a,b,c,ep=a.sqrt(),b.sqrt(),c.sqrt(),Box(2).sqrt()*ep
            return (b-ep).l>(c*(a+ep)).h
    else:
        q2=witness(count(k2))[3]
        ratio=maximum(Box(k1*k1)/(k0*k2),Box((N-k1)**2)/((N-k0)*(N-k2)))**m
        def check(ep,H):
            a,b,d,c=q0,q1,q2,ratio
            if H:a,b,d,c,ep=a.sqrt(),b.sqrt(),d.sqrt(),c.sqrt(),Box(2).sqrt()*ep
            return (b-ep).l>0 and ((b-ep)**2).l>(c*(a+ep)*(d+ep)).h
    return [threshold(lambda x:check(x,H)) for H in (True,False)]
def run():
    tl=Box(12450816304570)/10**14;th=Box(12450816304572)/10**14
    assert witness(tl)[0].h<0<witness(th)[0].l
    print('Root bracket',tl,th)
    p=Box(9)/20;r=Box(1)/20;s=p+p*(1-W(p))**2+2*r*(1-W(r))**2
    q=p*W(p)**2/(4*s)
    assert q.l>(Box(3322)/10**9).h and q.h<(Box(1)/4).l
    print('Same-support second law, cell zero',q,'success',s)
    for k in [75,86,284,1065]:
        _,s,q,qt=witness(count(k))
        print('k',k,'a',(N-k)//11,'s',s,'q ideal',q,'q incl T>=9',qt)
    print('Maximum monomial degree D, k1, proven lower bounds H and TV')
    for D,k in [(2,4464),(4,482),(8,163),(16,108),(32,86),(64,86),(128,86),(256,86)]:
        h,v=lower(k,D=D)
        assert h>0 and v>0
        print(D,k,f'{h/10**13:.13f}',f'{v/10**13:.13f}')
    print('IID row cap m, k1, k2, proven lower bounds H and TV')
    for m,k,l in [(8,581,4233),(16,471,2847),(32,361,1703),(64,284,1065),
                  (128,251,834),(256,207,570),(512,174,405),(1024,130,229),(4096,108,163)]:
        h,v=lower(k,l,m=m)
        assert h>0 and v>0
        print(m,k,l,f'{h/10**13:.13f}',f'{v/10**13:.13f}')
if __name__=='__main__':run()
