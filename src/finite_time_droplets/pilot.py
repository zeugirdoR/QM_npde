import numpy as np
from time import perf_counter
from roots import Grid
import transient as tr,challenger,fast_control
from truth import CASES,data,continuous_weights
for law,d,b in CASES:
    g=Grid(d,b)
    w=continuous_weights(law,g).mean(axis=0)
    for n in (4096,65536):
        tests=[];keys=[]
        for j in range(6):
            X=data(law,g,n,5000+j)
            row=[]
            for fn in [tr.fit,challenger.fit,fast_control.fit]:
                t=perf_counter()
                p,key=fn(g,X,True)
                tm=(perf_counter()-t)*1000
                row+=[np.sqrt(max(0,1-w@np.sqrt(p))),tm]
                if fn==tr.fit:
                    seq=tr.schedule(g,g.counts(X),key)
                    h=tr.propagate(g,seq)
                    assert max(abs(h*h-p))<1.e-10
                    keys.append((key,len(seq)))
            tests.append(row)
        print(law,n,'H,ms of droplet formula, direct, fast',np.round(np.mean(tests,axis=0),5),keys,flush=True)
