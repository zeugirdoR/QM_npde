"""Independent target-position readout, no spin or position selection."""
import numpy as np
rng=np.random.default_rng(54122)
t=.25
S=np.arctanh(t)
print('t, S, ratio, shots for a nominal 5-standard-error difference from S=t')
print(t,S,np.exp(2*S),int(np.ceil(20/(S-t)**2)))
print('shots, trials, RMS error of S, expected large-sample RMS, mean estimated S')
for n in [256,1024,4096,16384]:
    trials=1000
    errors=[]
    for _ in range(trials//25):
        # In 2D the squared radius of the circular biweight has law Beta(1,3).
        r2=rng.beta(1,3,(25,n))
        phi=rng.uniform(0,2*np.pi,(25,n))
        mean1=np.exp(S)*np.mean(r2*np.cos(phi)**2,axis=1)
        mean2=np.exp(-S)*np.mean(r2*np.sin(phi)**2,axis=1)
        errors.extend(.5*np.log(mean1/mean2)-S)
    rms=np.mean(np.square(errors))**.5
    predicted=np.sqrt(.8/n)
    print('%d %d %.8g %.8g %.8g'%(n,trials,rms,predicted,S+np.mean(errors)))
    assert abs(rms/predicted-1)<.12
