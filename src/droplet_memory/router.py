"""A bucket-brigade row memory with two-mode collisions and an empty state.
Addresses are MSB first. Ideal routes are sparse. Only exact zero-amplitude
branches are removed. Leaf phase errors are propagated as full complex matrices.
"""
import numpy as np
from math import pi,sqrt
from functools import reduce
H=np.array([[1.,1.],[1.,-1.]])/sqrt(2)
X=np.array([[0.,1.],[1.,0.]])
I=np.eye(2)
def contact(control,offset=0.):
    """H diag(1,exp(-i*(pi+offset)*control)) H with the ideal sign exact."""
    f=1 if control==0 else -np.exp(-1j*offset)
    return np.array([[1+f,1-f],[1-f,1+f]],complex)/2
def bits(i,w):
    return tuple(int(c) for c in f'{i:0{w}b}')
def descend(switches,depth):
    # Compute the complete unselected and selected path amplitudes.
    state=np.ones(1,complex)
    for level in range(depth):
        nxt=np.zeros(2*len(state),complex)
        for prefix,amp in enumerate(state):
            if amp==0: continue
            setting=switches[(1<<level)-1+prefix]
            assert setting in (0,1)
            nxt[2*prefix:2*prefix+2]=contact(setting)[:,0]*amp
        state=nxt
    return state
def path(switches,depth):
    a=descend(switches,depth)
    active=np.flatnonzero(a)
    assert len(active)==1 and a[active[0]]==1
    return (1<<depth)-1+int(active[0])
def program(address):
    switches=[None]*((1<<len(address))-1)
    input_modes=list(address)
    phase=1.
    for level in range(len(address)):
        v=path(switches,level)
        assert switches[v] is None
        input_modes[level],switches[v]=switches[v],input_modes[level]
        phase*=-1j # half-period hopping into an empty mode
    assert all(x is None for x in input_modes)
    return switches,input_modes,phase
def undo(switches,input_modes,phase):
    for level in reversed(range(len(input_modes))):
        v=path(switches,level)
        input_modes[level],switches[v]=switches[v],input_modes[level]
        phase*=1j
    assert all(x is None for x in switches)
    return tuple(input_modes),phase

def lookup(words,w,offset=0.):
    """Matrix on address and word after exact ideal route cleanup.
    Stationary data bits are eigenstates of all contact controls, so replacing
    them by their occupations is exact. offset is a common leaf phase missetting.
    """
    n=len(words)
    q=n.bit_length()-1
    assert 2**q==n and q>0 and all(0<=x<2**w for x in words)
    U=np.zeros((n<<w,n<<w),complex)
    for i in range(n):
        address=bits(i,q)
        switches,inp,phase=program(address)
        branch=descend(switches,q)
        assert np.array_equal(branch,np.eye(n)[i])
        # Sum over all leaves after routing and inverse routing. All other
        # output routes vanish because each ideal path is deterministic.
        lanes=[]
        for j in range(w):
            lane=sum(abs(amp)**2*contact(bits(words[l],w)[j],offset)
                     for l,amp in enumerate(branch))
            lanes.append(lane)
        word=reduce(np.kron,lanes)
        out,phase=undo(switches,inp,phase)
        assert out==address and phase==1
        rows=slice(i<<w,(i+1)<<w)
        U[rows,rows]=phase*word
    return U

def test():
    for control in (0,1):
        for off in (0,.07,-.1):
            raw=H@np.diag([1,np.exp(-1j*(pi+off)*control)])@H
            assert np.linalg.norm(raw-contact(control,off))<1.e-14
    rng=np.random.default_rng(8229)
    # Check every possible memory for a two-row, two-bit-word device
    # and every four-row binary memory.
    import itertools
    for n,w in [(2,2),(4,1)]:
        count=0
        for words in itertools.product(range(1<<w),repeat=n):
            U=lookup(words,w)
            dest=[(i<<w)+(v^word) for i,word in enumerate(words) for v in range(1<<w)]
            assert np.array_equal(U,np.eye(n<<w)[:,dest])
            count+=1
        print(n,w,'all',count,'files, all basis inputs exact')
    for n,w in [(4,4),(8,3),(16,4),(32,5)]:
        words=rng.integers(0,1<<w,n).tolist()
        U=lookup(words,w)
        dim=n<<w
        # This tests the full set of input columns and address phase coherence.
        dest=[(i<<w)+(v^word) for i,word in enumerate(words) for v in range(1<<w)]
        assert np.array_equal(U,np.eye(dim)[:,dest])
        y=rng.normal(size=(dim,3))+1j*rng.normal(size=(dim,3))
        y/=np.linalg.norm(y)
        print('n w',n,w,'round-trip error with reference',np.linalg.norm(U.conj().T@(U@y)-y))
    words=[1,5,9,15]
    U=lookup(words,4)
    psi=np.kron(np.ones(4)/2,np.eye(16)[0])
    out=U@psi
    assert np.allclose(np.linalg.svd(out.reshape(4,-1),compute_uv=False),[.5]*4)
    print('address entropy after load, bits',2)
    print('uniform-address Ramsey return after uncompute',abs(np.vdot(psi,U.conj().T@out))**2)
    print('same after perfect measurement of which of four leaves was visited',.25)
if __name__=='__main__': test()
