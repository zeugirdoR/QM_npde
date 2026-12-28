"""Recheck the dimension-growing parity witness using exact binomial sums."""
from math import sqrt, sin, fsum, comb
from itertools import product


def h2(a, b):
    return ((sqrt(1+a)-sqrt(1+b))**2 + (sqrt(1-a)-sqrt(1-b))**2)/4


def binom(n, p):
    return [comb(n, k)*p**k*(1-p)**(n-k) for k in range(n+1)]


def risk(a, n, gain=1., shots=None):
    """Return E H and E H^2 over independent training rows and optional raw parity shots."""
    values = []
    for k, pk in enumerate(binom(n, (1+a)/2)):
        b = gain*(2*k/n - 1)
        if shots is None:
            values.append((pk, h2(a,b)))
        else:
            for j, pj in enumerate(binom(shots, (1+b)/2)):
                values.append((pk*pj, h2(a,2*j/shots-1)))
    return fsum(p*sqrt(h) for p,h in values), fsum(p*h for p,h in values)


def bound(a, n, gain=1., shots=None):
    second = a*a + (1.-a*a)/n
    mse = (1.-gain)**2*a*a + gain*gain*(1.-a*a)/n
    if shots is not None:
        mse += (1-gain*gain*second)/shots
    return mse/(2*(1-a*a))


def run():
    checks = 0
    for a,n,g,shots in product([-.97,-.8,-.25,0.,.125,.8,.97], [1,5,16,48], [0.,.2,.8,1.], [None,1,16,64]):
        h,r = risk(a,n,g,shots)
        assert h*h <= r+1.e-13 and r<=bound(a,n,g,shots)+1.e-13
        checks+=1
    for d in range(2,8):
        a=.8; h=.1
        g=sin(h)**d
        slope=(risk(a,16,g)[1]-risk(a,16,-g)[1])/(2*g)
        assert abs(slope + a*(sqrt(1+a)-sqrt(1-a))/4) < 3.e-6
    print(checks, "finite-sample risk bounds checked. Six leading slopes checked.")
    print("a=.8. Uniform parity H",sqrt(h2(.8,0.)))
    for n,s in [(5,None),(16,None),(64,None),(64,64),(128,128)]:
        h,r=risk(.8,n,1.,s)
        print("n",n,"shots",s,"mean H",h,"mean H^2",r,"upper bound",bound(.8,n,1.,s))


if __name__=="__main__":
    run()
