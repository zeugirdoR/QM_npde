"""Encode overlapping memory pairs using a common flag and a pair-local conditional rotation."""
import numpy as np
import base,chip,memory_gate as gate
def pair_ops(f,z,M,a,t,reverse=False,dephase=False):
    g=f.g;b=g.bits;B=g.B
    assert 2<=M<=len(z)
    addr=list(range(g.m));mem=list(range(g.m,g.m+M));flag=g.m+M*(1+dephase)
    w=[('h',u) for u in addr]
    write=chip.mux('ry',flag,addr,np.pi*(f.labels!=0))
    lut=np.zeros(2*B*B)
    lut[B*B:].reshape(B,B)[1:,1:]=2*a
    def block(i):return addr[i*b:(i+1)*b]
    for u,(_,i,j,v) in zip(mem,z):
        write+=chip.mux('ry',u,block(i)+block(j)+[flag],lut)
    x,y='ZX' if reverse else 'XZ'
    record=[('cx',u,u+M) for u in mem] if dephase else []
    return chip.load(addr,f.p)+w+write+gate._sweep(mem,t,x)+record+gate._sweep(mem,t,y)+base.inverse(write)+w
