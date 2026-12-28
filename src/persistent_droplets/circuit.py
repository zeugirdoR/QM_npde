"""Compile the memory loop into unmeasured coherent pulses followed by a signal read."""
from pathlib import Path
from math import pi
import numpy as np
import quantum as q, bath, memory as mm
from roots import Grid,validation_loss
from tempfile import TemporaryDirectory

def source_phase(flag):
    return [q.op('x',flag),('u1',pi/3,(flag,)),q.op('x',flag)]
def kick(flag,reg,delta):
    # Change X-string to parity Z-string. For f=1 apply phases -delta,+delta.
    basis=[q.op('h',j) for j in reg]+[q.op('cx',j,reg[-1]) for j in reg[:-1]]
    return basis+[('u1',-delta,(flag,)),('cu1',2*delta,(flag,reg[-1]))]+q.inverse(basis)

def build(g,n,key,delta=mm.KICK,rounds=1):
    width,seq,m=q.compressed(g,n,key)
    if key[0]=='none':return width,seq,m
    # Split the old compact encoder into the preparation, tag T and inverse basis.
    left=next(j for j,(op,a,w) in enumerate(seq) if m in w)
    right=left+2*g.M+m
    load,T,back=seq[:left],seq[left:right],seq[right:]
    assert len(T)==2*g.M+m and sum(op=='ccx' for op,_,_ in T)==m
    loop=[]
    for j in range(rounds):
        D=source_phase(m)+kick(m,list(range(m+1,2*m+1)),delta*(1+.25*np.sin(j)))
        loop+=D+q.inverse(T)+source_phase(m)+T
    return width,load+T+loop+back,m

def program(g,n,key,delta=mm.KICK,rounds=1):
    return list(q.export(*build(g,n,key,delta,rounds)))

def all_counts(mapping,m,shots):
    data=np.zeros(1<<m,dtype=np.int64)
    for word,n in mapping.items():
        if not isinstance(word,str) or len(word)!=m or set(word)-set('01') or type(n) is not int or n<0:
            raise ValueError('Malformed count dictionary')
        data[int(word,2)]+=n
    if shots<1 or data.sum()!=shots:raise ValueError('Incomplete count total')
    return data

def fit_device(g,X,submit,S=mm.SHOTS):
    tr,v,n=g.split(X);log=[]
    def execute(n,key):
        lines=program(g,n,key)
        with TemporaryDirectory() as tmp:
            path=Path(tmp)/'program.qasm'
            path.write_text('\n'.join(lines)+'\n')
            counts=all_counts(submit(path,S),g.m,S)
        log.append(dict(key=key,counts=counts.tolist()))
        return counts
    key=min(mm.KEYS,key=lambda k:validation_loss((execute(tr,k)+.5)/(S+.5*g.M),v))
    return execute(n,key)/S,key,log
