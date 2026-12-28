"""Independent physical QASM replay, logical path sums and control checks."""
from collections import Counter
from functools import lru_cache
import hashlib,json,re
from cmath import exp
from math import cos,sin,fsum,sqrt
from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent


def require(ok,msg):
    if not ok:raise ValueError(msg)


def diff(x,y):
    require(len(x)==len(y),'Mismatched vector dimensions')
    return max(abs(a-b) for a,b in zip(x,y))


def tv(p,q):
    return fsum(abs(x-y) for x,y in zip(p,q))/2


def hell(p,q):
    return sqrt(fsum((sqrt(x)-sqrt(y))**2 for x,y in zip(p,q))/2)


def physical(qasm,m):
    """Replay primitive gates on all 4^m physical configurations, with no sector rule."""
    n=2*m;N=1<<n
    a=[0j]*N;a[0]=1.
    lines=qasm.splitlines()
    require(lines[:4]==['OPENQASM 2.0;', 'include "qelib1.inc";', f'qreg q[{n}];', f'creg c[{m}];'],'Header')
    require(lines[-m:]==[f'measure q[{2*j+1}] -> c[{j}];' for j in range(m)],'Wrong final readout')
    counts=Counter()
    for line in lines[4:-m]:
        instr=re.fullmatch(r'(cx|cz) q\[(\d+)\],q\[(\d+)\];',line)
        if instr:
            op,i,j=instr.groups();i=int(i);j=int(j)
            require(i!=j and max(i,j)<n,'Two-qubit target')
            c=1<<i;b=1<<j
            if op=='cx':
                for h in range(0,N,b*2):
                    for k in range(h,h+b):
                        if k&c:a[k],a[k+b]=a[k+b],a[k]
            else:
                for h in range(b,N,b*2):
                    for k in range(h,h+b):
                        if k&c:a[k]=-a[k]
        else:
            instr=re.fullmatch(r'(x|z|ry|u1)(?:\(([^)]+)\))? q\[(\d+)\];',line)
            require(instr is not None,'Unknown operation '+line)
            op,t,i=instr.groups();i=int(i)
            require(i<n and (t is not None)==(op in ('ry','u1')),'Single-qubit arguments')
            b=1<<i
            if op in ('z','u1'):
                z=-1 if op=='z' else exp(1j*float(t))
                for h in range(b,N,2*b):
                    for k in range(h,h+b):a[k]*=z
            elif op=='x':
                for h in range(0,N,2*b):
                    for k in range(h,h+b):a[k],a[k+b]=a[k+b],a[k]
            else:
                c=cos(float(t)/2);s=sin(float(t)/2)
                for h in range(0,N,2*b):
                    for k in range(h,h+b):
                        u,v=a[k],a[k+b]
                        a[k],a[k+b]=c*u-s*v,s*u+c*v
        counts[op]+=1
    # Sum every physical outcome by second-rail bits, including any non-code leakage.
    q=[0.]*(1<<m);leak=0.
    for root,z in enumerate(a):
        label=sum(((root>>(2*i+1))&1)<<i for i in range(m))
        p=abs(z)**2;q[label]+=p
        if any(((root>>(2*i))&3) not in (1,2) for i in range(m)):leak+=p
    out=[a[sum(1<<(2*i+((y>>i)&1)) for i in range(m))] for y in range(1<<m)]
    return q,out,leak,counts


@lru_cache(None)
def launch(m,bits,L,a,collide):
    """Real logical matrix V, propagated by direct row operations."""
    N=1<<m;V=[[float(i==j) for j in range(N)] for i in range(N)]
    for layer in range(L):
        for j in range(m):
            angle=a*(1+.25*cos((layer+1)*(j+1)))*((-1)**(layer+j))/(1<<(j%bits))
            c,s=cos(angle),sin(angle)
            for i in range(N):
                if i&(1<<j):continue
                k=i+(1<<j);u,v=V[i],V[k]
                V[i]=[c*x-s*y for x,y in zip(u,v)]
                V[k]=[s*x+c*y for x,y in zip(u,v)]
        if collide and layer+1<L:
            for i in range(N):
                odd=sum(((i>>j)&3)==3 for j in range(m-1) if j%2==layer%2)%2
                if odd:V[i]=[-v for v in V[i]]
    return V


def logical(x,m,bits,L,a,tau,collide=True,mask=0):
    V=launch(m,bits,L,a,collide);N=1<<m
    phases=[exp(-1j*tau*z.bit_count())*(-1)**((mask&z).bit_count()) for z in range(N)]
    paths=[[row[x]*row[y]*f for row,f in zip(V,phases)] for y in range(N)]
    amp=[sum(p) for p in paths]
    deph=[fsum(abs(v)**2 for v in p) for p in paths]
    return [abs(v)**2 for v in amp],amp,deph,paths


def validate(cfg,code):
    keys=('x','m','bits','L','a','tau','collide','mask')
    expected,amp,deph,paths=logical(**{k:cfg[k] for k in keys})
    q,b,leak,counts=physical(code,cfg['m'])
    m=cfg['m'];L=cfg['L'];links=sum((m-ell%2)//2 for ell in range(L-1)) if cfg['collide'] else 0
    wanted=Counter(x=m,cx=8*m*L,ry=4*m*L,cz=2*links,u1=m,z=cfg['mask'].bit_count())
    require(counts==wanted,f'Gate count mismatch {counts} != {wanted}')
    err=max(abs(fsum(q)-1.),abs(fsum(deph)-1.),diff(q,expected),diff(amp,b),leak)
    require(err<3.e-12,'Logical and physical mismatch')
    return q,err,leak,dict(counts)


def mean(rows):
    return [fsum(x)/len(rows) for x in zip(*rows)]


def main(save=False):
    items=json.loads((HERE/'manifest.json').read_text())
    names={v['file'] for v in items}
    require(len(names)==len(items)==56 and names=={f.name for f in HERE.glob('*.qasm')},'Wrong file set')
    laws={};verified={};mx=leak=0.;back=0.
    for cfg in items:
        path=HERE/cfg['file'];raw=path.read_bytes()
        require(hashlib.sha256(raw).hexdigest()==cfg['sha256'],'Wrong digest '+path.name)
        q,e,l,c=validate(cfg,raw.decode('ascii'))
        mx=max(mx,e);leak=max(leak,l)
        m,x,L,collide,mask,tau=[cfg[k] for k in ['m','x','L','collide','mask','tau']]
        require((m,cfg['bits']) in ((4,1),(6,2)) and L==m and cfg['a']==.55 and tau in (1.1,0.),'Unexpected parameters')
        identity=tau==0.
        if identity:back=max(back,diff(q,[int(i==x) for i in range(1<<m)]))
        key=(m,x,collide,mask,identity)
        require(key not in laws,'Duplicate program')
        laws[key]=q;verified[path.name]=dict(probabilities=q,gates=c,leak=l)
    require(back<3.e-12,'Echo inversion')
    V=launch(4,1,4,.55,True)
    x=0
    q,amp,pin,paths=logical(x,4,1,4,.55,1.1)
    masks=mean([laws[4,x,True,k,False] for k in range(16)])
    mux=diff(masks,pin);require(mux<3.e-12,'Midpoint dephasing')
    mx=max(mx,mux,back)
    y=max(range(1,16),key=lambda j:abs(q[j]-pin[j]))
    print('Max discrepancy',mx,'leakage',leak,'zero-kick error',back,'random-mask error',mux)
    print('Input 0. TV coherent vs pinched',tv(q,pin),'H',hell(q,pin))
    print('Off-diagonal example. y',y,'coherent',q[y],'pinched',pin[y],'cross terms',q[y]-pin[y],
          'nonzero midpoint contributions',sum(abs(z)>1.e-13 for z in paths[y]))
    def covariance(p):
        mean0=fsum(q for i,q in enumerate(p) if i&1)
        mean3=fsum(q for i,q in enumerate(p) if i&8)
        return fsum(q for i,q in enumerate(p) if (i&9)==9)-mean0*mean3
    print('Input 0 covariance of bits 0 and 3, coupled and free',
          covariance(q), covariance(laws[4,0,False,0,False]))
    require(abs(covariance(q))>.04 and abs(covariance(laws[4,0,False,0,False]))<1.e-12,
            'Output-correlation witness')
    print('Return to 0. Coherent',q[0],'pinched',pin[0],'cross terms',q[0]-pin[0])
    for row in [0,5,15]:
        a=laws[4,row,True,0,False];b=laws[4,row,False,0,False]
        print('Row',row,'collision vs free TV',tv(a,b),'H',hell(a,b))
    for flag in [False,True]:
        mat=[laws[4,i,flag,0,False] for i in range(16)]
        require(max(abs(fsum(x)-1.) for x in zip(*mat))<3.e-12,'Not bistochastic')
        require(max(abs(mat[i][j]-mat[j][i]) for i in range(16) for j in range(16))<3.e-12,'Not symmetric')
    rows=[0,0,0,0,3,3,6,12]
    full=mean([laws[4,i,True,0,False] for i in rows]);ind=mean([laws[4,i,False,0,False] for i in rows])
    midpoint=mean([logical(i,4,1,4,.55,1.1)[2] for i in rows])
    print('Pooled coupled vs free TV and H',tv(full,ind),hell(full,ind))
    print('Pooled coupled vs pinched TV and H',tv(full,midpoint),hell(full,midpoint))
    print('Six logical bits row 21, coupled vs free TV',tv(laws[6,21,True,0,False],laws[6,21,False,0,False]))
    record=dict(programs=verified,example=dict(rows=rows,coupled=full,free=ind,midpoint=midpoint))
    if save:(HERE/'verified.json').write_text(json.dumps(record,indent=1)+'\n')
    if (HERE/'verified.json').exists():
        old=json.loads((HERE/'verified.json').read_text())
        for name,v in verified.items():
            require(diff(v['probabilities'],old['programs'][name]['probabilities'])<3.e-12,'Saved predictions')
        for k in ['coupled','free','midpoint']:
            require(diff(record['example'][k],old['example'][k])<3.e-12,'Pooled predictions')
    for file in ['m4_x00_coupled.qasm','m4_x00_free.qasm','m6_x21_coupled.qasm']:
        print(file,verified[file]['gates'])
    print(len(items),'programs passed.')

if __name__=='__main__':main('--save' in sys.argv)
