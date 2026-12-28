"""Direct simulation of the feature circuit from the parent phase.py with bounded and exact Schmidt rank."""
from stress import *
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import phase
from math import pi,cos,sin
@lru_cache(maxsize=None)
def setup(K,D):
    result=[]
    for t in range(D):
        v=np.array([.62+.17*cos(.71*j+.37*t) for j in range(K-1)])
        E=np.exp(-1j*v[:,None]*[1,-1,-1,1])
        W=[]
        for x in phase.T:
            W.append(np.asarray([one('Z',.37*cos(j+2*t))@one('Y',2*(.72+.25*sin(1.11*j+.53*t))*(x-pi/4))@one('X',.49+.18*cos(.87*j-.4*t)+.23*sin(.87*t+.6*j)) for j in range(K)]))
        result.append((np.array(W),E))
    return result
def make(K,D,k,cap):
    x=phase.T[k]
    A=[np.array([cos(x),sin(x)],complex).reshape(1,2,1) for j in range(K)]
    for t,(W,E) in enumerate(setup(K,D)):
        right=t%2==0
        for j in (range(K-1) if right else range(K-2,-1,-1)):
            L,R=A[j],A[j+1];l,h=L.shape[0],R.shape[2]
            B=L.reshape(l*2,-1)@R.reshape(-1,2*h)
            B.reshape(l,4,h)[:]*=E[j].reshape(1,4,1)
            U,s,V=np.linalg.svd(B,full_matrices=False)
            r=min(len(s),cap);s=s[:r]/np.linalg.norm(s[:r])
            if right:
                A[j]=U[:,:r].reshape(l,2,r)
                A[j+1]=(s[:,None]*V[:r]).reshape(r,2,h)
            else:
                A[j]=(U[:,:r]*s).reshape(l,2,r)
                A[j+1]=V[:r].reshape(r,2,h)
        A=[w@a for w,a in zip(W[k],A)]
    return A
def overlap(A,B):
    c=np.ones((1,1),complex)
    for a,b in zip(A,B):c=a[:,0,:].conj().T@c@b[:,0,:]+a[:,1,:].conj().T@c@b[:,1,:]
    return abs(c[0,0])**2
def gram(K,D,cap):
    states=[make(K,D,k,cap) for k in range(17)]
    G=np.empty((17,17))
    for j in range(17):
        for k in range(j+1):G[j,k]=G[k,j]=overlap(states[j],states[k])
    assert max(abs(np.diag(G)-1))<1e-10
    return G
def metrics(H,G):
    H=np.asanyarray(H);err=abs(H-G)
    result={'kernel_max':float(err.max()),'kernel_rms':float(np.sqrt((err**2).mean()))}
    for n in [1,16,128]:
        scale=.5*(np.sin(phase.T[:,None]+phase.gains(n)*phase.DELTA)**2-phase.IDX[:,None]/16)
        q=(H-G)*scale
        F=phase.binmass(np.linspace(0.,1.,101))
        result[str(n)]={'max':float(abs(q).max()),'rms':float(np.sqrt((q*q).mean())),'mean_grid_max':float(abs(F@q@F.T).max())}
    return result
def run():
    out=[]
    for K,D in [(4,3),(4,4),(8,8),(12,12),(16,16)]:
        tick=perf_counter()
        v=np.array([phase.evolve(K,phase.feature(a,K,D)) for a in phase.T])
        mid=np.array([ent(x,K) for x in v])
        G=abs(v.conj()@v.T)**2
        assert abs(G-phase.kernel(K,D)).max()<1e-10 if K<=12 else True
        ref=perf_counter()-tick
        table={}
        for cap in sorted(set([min(1<<(K//2),a) for a in (4,8,16,32,64)])):
            tick=perf_counter();H=gram(K,D,cap);elapsed=perf_counter()-tick
            row=dict(**metrics(H,G),sec=elapsed,approx=H.tolist())
            if cap>=1<<(K//2):assert row['kernel_max']<1e-10
            table['mps'+str(cap)]=row
        for key,H in [('zero',np.zeros_like(G)),('diag',np.eye(17)),('one',np.ones_like(G)),('product',np.cos(2*phase.DELTA)**(2*K))]:
            table[key]=metrics(H,G)
        out.append(dict(width=K,depth=D,exact=G.tolist(),metrics=table,reference_sec=ref,central=mid.tolist()))
        Path('overlap.json').write_text(json.dumps(out,separators=(',',':')))
        print('width',K,'depth',D,'elapsed exact',ref,'mean entropy, F8, F16',mid.mean(axis=0),flush=True)
        print('method kernel_max kernel_rms q1max q16max q16rms q16_grid_max q128max')
        for key,row in table.items():
            print(key,*['%.7g'%a for a in (row['kernel_max'],row['kernel_rms'],row['1']['max'],row['16']['max'],row['16']['rms'],row['16']['mean_grid_max'],row['128']['max'])],flush=True)
if __name__=='__main__':run()
