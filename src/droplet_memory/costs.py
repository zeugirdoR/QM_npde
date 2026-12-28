"""Resource and erasure accounting. All reliabilities below are hypothetical."""
import numpy as np
from math import log,exp,log1p,ceil,sqrt
from experiment import WORDS,kernel,resources,trials,laws

def table_errors():
    # Exact error in the fitted mean caused by all 2^16 static bit-flip masks.
    # Two-bit coordinates in four 4-bit rows. No attempt to verify or repair rows.
    masks=np.arange(1<<16,dtype=np.uint32)
    count=np.array([int(i).bit_count() for i in masks])
    def truth(y): return np.maximum(0.,1-((y//4)**2+(y%4)**2)/10)**2
    means=sum(truth(((masks>>(4*j))&15)^word) for j,word in enumerate(WORDS))/4
    assert abs(means[0]-np.mean([kernel(y) for y in WORDS]))<1.e-12
    for p in [1.e-5,1.e-4,1.e-3,.01]:
        prob=p**count*(1-p)**(16-count)
        assert abs(prob.sum()-1)<1.e-12
        err=abs(means-means[0])
        print('static',p,'RMS shift',np.sqrt(prob@(err**2)),'P(error>.05)',prob@(err>.05))

def run():
    table_errors()
    print('Smooth pointer program copies needed at d=2, displacement=h/2^b, error<=1/3:')
    for b in [4,8,12,16]: print(b,ceil(log(9/8)/(-2*log1p(-2.**(-2*b)))))
    print('Classical Hoeffding reads at error .05, failure .05:',ceil(log(40)/(2*.05**2)))
    R=resources(4,4,4096)
    delta,law=laws(4096)
    rng=np.random.default_rng(299468)
    print('prep success, per-event survival loss p, one-bit read efficiency, intact probability, estimate mean, success, RMS, erased/360000')
    for prep,p,bit in [(.99,0,.99),(.99,1.e-6,.999),(.99,1.e-6,.99),(.99,1.e-6,.95),(.99,2.e-6,.99)]:
        s=prep*exp(log1p(-p)*R['record_events'])*bit**12
        print(prep,p,bit,s,*trials(delta,law,rng,survive=s))
    # Physical 3D compact orbital with two distinguishable equal-mass atoms.
    u,wg=np.polynomial.legendre.leggauss(32)
    radius=(u+1)/2
    c3=105/(32*np.pi)
    density=c3*(1-radius**2)**2
    assert abs(2*np.pi*(wg@(radius**2*density))-1)<1.e-13
    overlap=2*np.pi*(wg@(radius**2*density**2))
    assert abs(overlap-35/(22*np.pi))<1.e-13
    contact_time=1/(2*5000*(70/11)*.025)
    reads=R['lookups']
    contacts=R['events']-2*R['q']
    print('Compact 3D mode example, contact, read, record and all attempts [seconds]',
          contact_time,contact_time*contacts,contact_time*contacts*reads/R['records'],contact_time*contacts*reads)
    print('Simple elapsed-time model for a branch with equal event durations, excluding arithmetic and loading')
    for n,w in [(4,4),(32,24),(2**20,128)]:
        R=resources(n,w,4096)
        print('n,width,branch events per query, per-record seconds at one microsecond, all-record seconds',n,w,R['events'],R['record_events']*1.e-6,R['active']*1.e-6)
if __name__=='__main__': run()
