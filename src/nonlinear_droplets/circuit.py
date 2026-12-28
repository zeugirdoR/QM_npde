"""Elementary gate synthesis for coherent Fejer shrinkage, including cleanup and all outcomes."""
from math import pi,sqrt,atan2,acos
from collections import Counter
import numpy as np
from base import inverse,select_y,phase0,qft,conjunction
import filter
from roots import Grid

def rootprep(n,reg,work):
    # Descending prefixes. A zero-mass branch is skipped.
    x=np.asarray(n,dtype=float);out=[]
    for j in reversed(range(len(reg))):
        groups=x.reshape(-1,2,1<<j).sum(axis=2)
        for key,(lo,hi) in enumerate(groups):
            if hi<=0:continue
            ang=2*atan2(sqrt(hi),sqrt(lo))
            if j==len(reg)-1:out.append(('ry',ang,reg[j]))
            else:out+=select_y(list(reg[j+1:]),key,reg[j],ang,work)
    return out
def axes(g,reg):
    return [op for i in range(g.d) for op in qft(reg[g.bits*i:g.bits*(i+1)])]
def cp0(w,ctrl,work):
    return [('x',ctrl)]+phase0(w+[ctrl],pi,work)+[('x',ctrl)]
def toggle(w,t,work):
    x=[('x',j) for j in w]
    prem,j=conjunction(w,work)
    return x+prem+[('cx',j,t)]+inverse(prem)+inverse(x)
def specs(g,R):
    if R<2 or R&(R-1):raise ValueError('Use R a power of two >= 2')
    m=g.m;l=R.bit_length()-1
    s=list(range(m));r=list(range(m,2*m));clock=list(range(2*m,2*m+l))
    mark=2*m+l;cal=mark+1;work=cal+1
    tags=list(range(work+work-1,work+work-1+m))
    return s,r,clock,mark,cal,work,tags
def core(g,n,R):
    s,r,clock,mark,cal,work,tags=specs(g,R)
    sr=rootprep(n,s,work)+axes(g,s);P=rootprep(n,r,work)+axes(g,r)
    compare=[('cx',i,j) for i,j in zip(s,r)]
    timeH=[('h',i) for i in clock]
    v=P+timeH
    for h,ctrl in enumerate(clock):
        # If enabled, perform (2|c><c|-I)(I-2|k><k|) on the reference. Sign matters.
        oracle=compare+cp0(r,ctrl,work)+inverse(compare)
        reflect=inverse(P)+cp0(r,ctrl,work)+P+[('u1',pi,ctrl)]
        v+=(oracle+reflect)*(1<<h)
    v+=timeH
    # Set mark iff the time test returns zero and the signal is not DC.
    mark_op=toggle(clock,mark,work)+toggle(clock+s,mark,work)
    return sr+v+mark_op+inverse(v)
def construct(g,n,R=8,levels=2,exact=False):
    if len(n)!=g.M or min(n)<0 or sum(n)<=0:raise ValueError('Need nonnegative counts of full length.')
    if not isinstance(levels,int) or levels<0:raise ValueError('Use nonnegative levels.')
    s,r,clock,mark,cal,work,tags=specs(g,R)
    good=r+clock+[mark,cal];source=s+good
    base=core(g,n,R)
    if exact:
        v=filter.state(filter.spectrum(g,np.asarray(n)),R)
        steps,scale=filter.calibration(float(v@v));phi=pi
        base+=[('ry',2*acos(scale),cal)]
    else:steps=levels;phi=pi/3
    sg=phase0(good,phi,work);ss=phase0(source,phi,work)
    out=base.copy()
    for j in range(steps):
        sub=base if exact else out
        out=out+sg+inverse(sub)+ss+sub
    # Record the signal mode iff the work is not clean. This erases no measurement.
    # Copy to tags, then undo on the all-zero work subspace only.
    out+=[('cx',a,b) for a,b in zip(s,tags)]
    prep,i=conjunction(good,work)
    mask=[('x',b) for b in good]+prep
    out+=mask+[('ccx',i,a,b) for a,b in zip(s,tags)]+inverse(mask)
    out+=inverse(axes(g,s))
    return out
def export(g,n,R=8,levels=2,exact=False):
    ops=construct(g,n,R,levels,exact)
    nq=specs(g,R)[-1][-1]+1
    text=['OPENQASM 2.0;','include "qelib1.inc";',f'qreg q[{nq}];',f'creg c[{g.m}];']
    for name,*s in ops:
        if name in ('ry','u1','cu1'):name+=f'({s.pop(0):.17e})'
        text.append(name+' '+','.join(f'q[{j}]' for j in s)+';')
    text.extend(f'measure q[{j}] -> c[{j}];' for j in range(g.m))
    return '\n'.join(text)+'\n'
