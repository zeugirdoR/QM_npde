"""OpenQASM 2 generators. The score circuit uses an explicit reversible count ROM.
Each operation tuple is (name, rotation angle or None, wires). Only u1, cu1 and
ry have angles. Phase estimation uses a sine window prepared by binary rotations.
"""
from math import pi,log2
from gain import decode

def inverse(gates):
    return [(tag,(-theta if theta is not None else None),q) for tag,theta,q in reversed(gates)]

def emit(n,seq,read):
    yield 'OPENQASM 2.0;'
    yield 'include "qelib1.inc";'
    yield f'qreg q[{n}];'
    yield f'creg c[{len(read)}];'
    for tag,theta,q in seq:
        if theta is not None:tag+=f'({theta:.19f})'
        yield tag+' '+','.join('q[%d]'%i for i in q)+';'
    for i,w in enumerate(read):
        yield f'measure q[{w}] -> c[{i}];'

def write(path,n,seq,read):
    with open(path,'w') as f:
        for line in emit(n,seq,read):f.write(line+'\n')

def op(s,*q):return (s,None,q)
def ry(u,t):return ('ry',float(u),(t,))
def cry(c,t,u):
    return [ry(u/2,t),op('cx',c,t),ry(-u/2,t),op('cx',c,t)]

def pulse_seq(m,pulses,branch=None):
    gates=[]
    for j,s,u in pulses:
        xx=[op('cx',k,j) for k in range(m) if (s>>k)&1]
        gates+=xx
        gates+=([ry(2*u,j)] if branch is None else cry(branch,j,2*u))
        gates+=xx[::-1]
    return gates

def final_circuit(m,pulses):
    return m,[op('h',i) for i in range(m)]+pulse_seq(m,pulses),list(range(m))

def and_word(bits,tmp):
    if len(bits)==1:return [],bits[0]
    assert len(tmp)>=len(bits)-1
    seq=[op('ccx',bits[0],bits[1],tmp[0])]
    for i in range(2,len(bits)):
        seq.append(op('ccx',tmp[i-2],bits[i],tmp[i-1]))
    return seq,tmp[len(bits)-2]

def match(bits,tmp,word):
    seq=[op('x',b) for j,b in enumerate(bits) if ((word>>j)&1)==0]
    comp,ok=and_word(bits,tmp)
    return seq+comp,ok

def score_circuit(d,pulses):
    """Flag F and branch H are distinct. Only H is read. Count and scratch are clean."""
    m,k=d.m,d.k
    n=m+k+2+max(m-1,k)
    data=list(range(m));reg=list(range(m,m+k))
    flag=m+k;h=flag+1
    tmp=list(range(h+1,n))
    load=[]
    for x,count in enumerate(d.counts):
        if not count:continue
        seq,ok=match(data,tmp,x)
        load+=seq+[op('cx',ok,r) for j,r in enumerate(reg) if (int(count)>>j)&1]+seq[::-1]
    gates=[op('h',b) for b in data+[h]]+load
    # The high bit in reg+[h] must be zero so this acts only on the data branch.
    for count,u in zip(d.symbols,d.angles):
        seq,ok=match(reg+[h],tmp,int(count))
        gates+=seq+cry(ok,flag,float(u))+seq[::-1]
    gates+=load[::-1]+pulse_seq(m,pulses,h)+[op('h',h)]
    return n,gates,[h]

def controlled_zero(control,system,tmp):
    # A phase -1 iff control is set and the entire logical system is zero.
    start=[op('x',i) for i in system]
    seq,ok=and_word([control]+system[:-2],tmp)
    last=system[-1]
    return start+seq+[op('h',last),op('ccx',ok,system[-2],last),op('h',last)]+seq[::-1]+start

def invfft(reg):
    # QFT convention |x> -> sum_y exp(2 pi i x y/L)|y>/sqrt(L)
    qft=[]
    for j in reversed(range(len(reg))):
        qft.append(op('h',reg[j]))
        for k in reversed(range(j)):
            qft.append(('cu1',pi/2**(j-k),(reg[k],reg[j])))
    for j in range(len(reg)//2):qft.append(op('swap',reg[j],reg[-1-j]))
    return inverse(qft)

def phase_circuit(d,pulses,L):
    """Streaming generator. L=2**b. Each shot executes 2*L-1 prepares/inverses."""
    b=int(log2(L));assert L==1<<b and b>=2
    n,A,read=score_circuit(d,pulses);h=read[0];Ai=inverse(A)
    reg=list(range(n,n+b))
    clean=list(range(d.m,d.m+d.k))+list(range(h+1,n))
    system=list(range(d.m))+[h-1,h]
    def stream():
        yield from A
        for x in reg[:-1]:yield op('h',x)
        yield op('x',reg[-1])
        for j,x in enumerate(reg[:-1]):yield from cry(x,reg[-1],-2*pi*(1<<j)/L)
        # Q = A(I-2|0><0|)A^dagger Z_h, cos(phi) = -mu.
        # Unconditional A^dagger and A cancel on the control-zero path.
        for j,x in enumerate(reg):
            ref=controlled_zero(x,system,clean)
            for _ in range(1<<j):
                yield op('cz',x,h)
                yield from Ai
                yield from ref
                yield from A
        yield from invfft(reg)
    return n+b,stream(),reg

def raw_mean(counts,bits,nshot,phase=False):
    total=0;weighted=0.
    for word,n in counts.items():
        if (len(word)!=bits or set(word)-set('01') or type(n) is not int or n<0):
            raise ValueError('Expected ordinary integer counts and binary words')
        total+=n
        y=int(word,2)
        weighted+=n*(decode(y,1<<bits) if phase else 1-2*y)
    if nshot<=0 or total!=nshot:raise ValueError('Incomplete acquisition')
    return float(weighted/nshot)

def coherent_switch(d,active,proposal,L):
    """One feedback move with no intermediate measurement. Read all model bits.
    The score register coherently determines whether a pulse acts on a fresh
    model. It is traced out at the end. Ties choose the original model.
    """
    from gain import ordered
    from math import sin
    j,s,t=proposal
    probe=ordered(active+[(j,s,pi/2+t/2)])
    n,stream,reg=phase_circuit(d,probe,L)
    flag=d.m+d.k
    clean=list(range(d.m,flag))+list(range(flag+2,reg[0]))
    need=max(0,len(reg)-1-len(clean))
    tmp=clean+list(range(n,n+need))
    mod=list(range(n+need,n+need+d.m))
    def mapped(entries,branch=None):
        remap=mod+[branch]
        for tag,angle,wires in pulse_seq(d.m,entries,d.m if branch is not None else None):
            yield tag,angle,tuple(remap[r] for r in wires)
    def seq():
        yield from stream
        for x in mod:yield op('h',x)
        yield from mapped([g for g in ordered(active) if g[0]<=j])
        for code in range(L):
            if sin(t/2)*decode(code,L)<=0:continue
            test,ctrl=match(reg,tmp,code)
            yield from test
            yield from mapped([proposal],ctrl)
            yield from test[::-1]
        yield from mapped([g for g in ordered(active) if g[0]>j])
    return mod[-1]+1,seq(),mod
