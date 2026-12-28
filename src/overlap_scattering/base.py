"""Elementary clean-workspace operations shared by the circuit synthesizer."""
from math import pi

def inverse(seq):
    return [(name,-s[0],*s[1:]) if name in ('ry','cu1','u1') else (name,*s) for name,*s in reversed(seq)]
def conjunction(controls,work):
    if not controls:raise ValueError('Use at least one control')
    seq=[];prev=controls[0]
    for j,t in enumerate(controls[1:]):
        seq.append(('ccx',prev,t,work+j));prev=work+j
    return seq,prev
def matching(controls,value):
    return [('x',j) for i,j in enumerate(controls) if not (value>>i)&1]
def select_y(controls,value,target,angle,work):
    if abs(angle)<1.e-15:return []
    a=matching(controls,value);prep,t=conjunction(controls,work)
    return a+prep+[('ry',angle/2,target),('cx',t,target),('ry',-angle/2,target),('cx',t,target)]+inverse(prep)+inverse(a)
def phase0(controls,phi,work):
    a=matching(controls,0);prep,t=conjunction(controls,work)
    return a+prep+[('u1',phi,t)]+inverse(prep)+inverse(a)
def qft(w):
    seq=[]
    for j in reversed(range(len(w))):
        seq.append(('h',w[j]))
        for k in range(j-1,-1,-1):seq.append(('cu1',pi/2**(j-k),w[k],w[j]))
    for i in range(len(w)//2):
        a,b=w[i],w[-1-i];seq+=[('cx',a,b),('cx',b,a),('cx',a,b)]
    return seq
