"""Width register + pairs in one circuit. 3 data qubits, 1 probe, 2 width qubits (4 widths). Angles theta_ij(h)=t K_h: ZZ rotations multiplexed by the width register."""
import numpy as np, itertools, json, sys, warnings; warnings.filterwarnings('ignore')
from qiskit import QuantumCircuit, transpile
from qiskit.quantum_info import Statevector
from qiskit.circuit.library import PauliEvolutionGate
from qiskit_aer import AerSimulator
from qiskit_ibm_runtime.fake_provider import FakeFez
X=np.array([-1.0,-.2,.9]); S=np.array([.15,.4,1.1,3.]); t=np.pi/4; xs=np.linspace(-3,3,13); N=4
def angles(x,s): p=np.r_[x,X]; return t*np.exp(-(p[:,None]-p[None])**2/(2*s))
def circ(x,mode):   # mode: 'avg' width register measured/ignored, 'mix' widths interfere, 'pair' widths inside the angles (no register), number = one width
    reg=mode in('avg','mix'); q=QuantumCircuit(N+2*reg); q.h(range(N+2*reg)); T=np.array([angles(x,s) for s in S])
    for i,j in itertools.combinations(range(N),2):
        v=T[:,i,j]
        if not reg: q.rzz(-2*(v.mean() if mode=='pair' else v[mode]),i,j); continue
        for b in range(4):   # Walsh coefficients of the angle over the two width qubits
            c=np.mean([v[h]*(-1)**bin(h&b).count('1') for h in range(4)]); w=[N+k for k in range(2) if b>>k&1]; ch=[i]+w
            for a in ch: q.cx(a,j)
            q.rz(-2*c,j)
            for a in reversed(ch): q.cx(a,j)
    q.h(range(N)); 
    if mode=='mix': q.h([N,N+1])
    return q
def amp1(x,s):
    T=angles(x,s); e=np.array(list(itertools.product([1,-1],repeat=N))); return (np.prod(e,1)*np.exp(1j*sum(T[i,j]*e[:,i]*e[:,j] for i,j in itertools.combinations(range(N),2)))).mean()
def allones(q,mode):
    P=Statevector(q).probabilities(); n=q.num_qubits; return sum(P[k] for k in range(2**n) if k&15==15 and (mode!='mix' or k>>4==0))
A=np.array([[amp1(x,s) for s in S] for x in xs]); out={}
th={'avg':(abs(A)**2).mean(1),'mix':abs(A.mean(1))**2}
for m in ('avg','mix'):
    sv=np.array([allones(circ(x,m),m) for x in xs]); print(m,'circuit vs formula, max error %.1e'%abs(sv-th[m]).max(),' chance of the wanted outcome, mean over x %.4f'%sv.mean())
k=np.array([[allones(circ(x,h),h) for h in range(4)] for x in xs]); print('width register ignored = random width per shot: max difference %.1e'%abs(k.mean(1)-th['avg']).max())
th['pair']=np.array([allones(circ(x,'pair'),'pair') for x in xs]); print('pair: chance %.4f'%th['pair'].mean())
fez=FakeFez(); noisy=AerSimulator.from_backend(fez); sh=4096; nm=lambda p:p/p.sum()
for m in ('avg','mix','pair'):
    qs=[]
    for x in xs: q=circ(x,m); q.measure_all(); qs.append(q)
    tq=min((transpile(qs,fez,optimization_level=3,seed_transpiler=sd) for sd in range(3)),key=lambda c:np.mean([sum(g.operation.num_qubits==2 for g in y.data) for y in c])); g2=np.mean([sum(g.operation.num_qubits==2 for g in y.data) for y in tq])
    cn=noisy.run(tq,shots=sh,seed_simulator=5).result().get_counts(); p=np.array([sum(v for b,v in c.items() if int(b,2)&15==15 and (m!='mix' or int(b,2)>>4==0)) for c in cn])/sh
    ideal=np.random.default_rng(1).binomial(sh,th[m])/sh
    H=lambda a,b:1e3*(1-np.sqrt(nm(a)*nm(b)).sum()); print(f'{m:5s} two-qubit gates {g2:.1f} | error of the read-out curve x1000: ideal shots {H(ideal,th[m]):.2f}, noise model {H(p,th[m]):.2f} | hits per 1000 shots, noise model {1e3*p.mean():.0f}')
