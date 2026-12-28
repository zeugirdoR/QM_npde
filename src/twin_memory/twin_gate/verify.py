"""Independent gate replay, masked-ensemble averages and interference tests."""
from pathlib import Path
from math import cos,sin,sqrt,pi,prod
from cmath import exp
from collections import Counter
import hashlib, itertools, json, re, runpy, sys

HERE=Path(__file__).resolve().parent


def need(condition,message):
    if not condition:raise RuntimeError(message)


def action(v,x,y,gamma,L,s,k):
    """A single abstract layer, in order A, E, B, E†."""
    w=len(x);N=1<<w
    if k in (0,2):
        for i,a in enumerate(x if k==0 else y):
            t=(a if k==0 else s*a)/(2*L)
            c,d=cos(t),sin(t)
            for m in range(N):
                if m>>i&1:continue
                n=m|(1<<i);u,z=v[m],v[n]
                v[m],v[n]=c*u-d*z,d*u+c*z
    else:
        t=gamma if k==1 else -gamma
        c,d,p=cos(t),sin(t),exp(1j*t)
        for parity in ((0,1) if k==1 else (1,0)):
            for i in range(parity,w-1,2):
                for m in range(N):
                    q=m>>i&3
                    if q==3:v[m]*=p
                    elif q==2:
                        n=m^(3<<i);u,z=v[m],v[n]
                        v[m],v[n]=c*u-d*z,d*u+c*z


def logical(x,y,gamma,L,s,masks=None):
    """Dense logical state. Memory j is bit j of its basis index."""
    w=len(x);N=1<<w
    need(L>=1 and w==len(y) and s in (-1,1),'Dimensions')
    if masks is None:masks=[0]*(4*L-1)
    need(len(masks)==4*L-1,'Number of masks')
    v=[0j]*N;v[0]=1.
    for a in range(4*L):
        action(v,x,y,gamma,L,s,a%4)
        if a<len(masks) and masks[a]:
            for m in range(N):
                if (int(masks[a])&m).bit_count()%2:v[m]=-v[m]
    return v


def physical(code):
    """Execute only the primitive gates in the source, before terminal readout."""
    lines=code.splitlines()
    n=int(re.fullmatch(r'qreg q\[(\d+)\];',lines[2]).group(1))
    need(lines[:4]==['OPENQASM 2.0;','include "qelib1.inc";',f'qreg q[{n}];',f'creg c[{n}];'],'Header')
    need(lines[-n:]==[f'measure q[{i}] -> c[{i}];' for i in range(n)],'Measurements')
    N=1<<n
    v=[0j]*N;v[0]=1.
    for line in lines[4:-n]:
        two=re.fullmatch(r'cx q\[(\d+)\],q\[(\d+)\];',line)
        if two:
            i,j=map(int,two.groups())
            need(i!=j and i<n and j<n,'Control and target')
            for m in range(N):
                if m>>i&1 and not m>>j&1:
                    z=m^(1<<j);v[m],v[z]=v[z],v[m]
            continue
        one=re.fullmatch(r'(ry|rz|u1|z|h|s|sdg)(?:\(([-+0-9.eE]+)\))? q\[(\d+)\];',line)
        need(one is not None,'Primitive '+line)
        op,t,i=one.groups();i=int(i)
        need(i<n and (t is not None)==(op in ('ry','rz','u1')),'Gate argument')
        if t is not None:t=float(t)
        if op in ('ry','h'):
            if op=='h':a=b=c=sqrt(.5);d=-a
            else:a=d=cos(t/2);c=sin(t/2);b=-c
            for m in range(N):
                if m>>i&1:continue
                z=m^(1<<i);u,w=v[m],v[z]
                v[m],v[z]=a*u+b*w,c*u+d*w
        else:
            if op=='rz':diag=(exp(-.5j*t),exp(.5j*t))
            elif op=='u1':diag=(1.,exp(1j*t))
            else:diag=(1.,{'z':-1.,'s':1j,'sdg':-1j}[op])
            for m in range(N):v[m]*=diag[m>>i&1]
    return v


def projector_control(x,y,gamma,L,s,mode):
    """Exact mixed-state terminal probabilities for fully random Z masks."""
    need(mode in ('coh','bridge','cut','deph'),'Mode')
    N=1<<len(x)
    rho=[[0j]*N for _ in range(N)];rho[0][0]=1.
    for a in range(4*L):
        # Apply U to the columns and U* to transposed rows.
        cols=[list(v) for v in zip(*rho)]
        for v in cols:action(v,x,y,gamma,L,s,a%4)
        rho=[]
        for v in zip(*cols):
            z=[i.conjugate() for i in v];action(z,x,y,gamma,L,s,a%4)
            rho.append([i.conjugate() for i in z])
        if a<4*L-1 and (mode=='deph' or (mode=='bridge' and a%4==1) or (mode=='cut' and a%4==3)):
            for i in range(N):
                for j in range(N):
                    if i!=j:rho[i][j]=0j
    return [rho[i][i].real for i in range(N)]


def error(a,b):
    need(len(a)==len(b),'Dimension mismatch')
    return max(abs(x-y) for x,y in zip(a,b))


def tv(a,b):
    return .5*sum(abs(x-y) for x,y in zip(a,b))


def mask_checks():
    worst=0.;paths=0
    for w,L,mode in [(1,2,'deph'),(2,1,'deph'),(3,1,'deph'),(3,2,'bridge'),(3,3,'cut'),(4,2,'cut')]:
        cfg=([.81,-.52,1.33,.47][:w],[.97,-.32,-.59,.78][:w],.78,L,-1)
        want=projector_control(*cfg,mode)
        bins=[0.]*(1<<w)
        choices=[range(1<<w) if mode=='deph' or (mode=='bridge' and i%4==1) or (mode=='cut' and i%4==3)
                 else [0] for i in range(4*L-1)]
        count=prod(map(len,choices));paths+=count
        for mask in itertools.product(*choices):
            for i,z in enumerate(logical(*cfg,mask)):bins[i]+=abs(z)**2/count
        worst=max(worst,error(want,bins))
    need(worst<1e-11,'Mask average')
    return dict(paths=paths,worst=worst)


def control_checks():
    """Test the independent-swap reduction and the unmixed arm identity."""
    worst=arm=0.; cases=0
    for w in (1,2,3,4,5):
        x=[1.12,-.36,.95,.71,-.12][:w];y=[-.45,1.13,-1.28,.51,.19][:w]
        N=1<<w
        edges=[i for k in (0,1) for i in range(k,w-1,2)]
        for L,gamma in ((1,.71),(3,1.24),(4,-.29)):
            p=[0.]*N;p[0]=1.
            for _ in range(L):
                for angles,order in [(x,edges),(y,edges[::-1])]:
                    for j,t in enumerate(angles):
                        prob=sin(t/(2*L))**2
                        p=[(1-prob)*v+prob*p[k^(1<<j)] for k,v in enumerate(p)]
                    for i in order:
                        prob=sin(gamma)**2
                        p=[(1-prob)*v+prob*p[k^(3<<i)] if (k>>i&3) in (1,2) else v for k,v in enumerate(p)]
            for sign in (-1,1):
                cases+=1
                mixed=projector_control(x,y,gamma,L,sign,'deph')
                worst=max(worst,error(p,mixed))
                probs=[sin((a+sign*b)/2)**2 for a,b in zip(x,y)]
                analytic=[prod(u if k>>i&1 else 1-u for i,u in enumerate(probs)) for k in range(N)]
                exact=[abs(z)**2 for z in logical(x,y,0.,L,sign)]
                arm=max(arm,error(analytic,exact))
    need(max(worst,arm)<1.e-11,'Classical or unmixed control mismatch')
    return dict(arm_cases=cases,dephasing_max=worst,unmixed_max=arm)


def witness():
    x,y,gamma,L=[1.17,-.88,.61,.93],[.95,.73,-1.18,.58],.81,3
    cfg=(x,y,gamma,L,1)
    v=logical(*cfg);p=[abs(u)**2 for u in v]
    alt=[0j]*len(v);alt[0]=1.
    for _ in range(L):
        for k in (1,2,3,0):action(alt,*cfg,k)
    rev=[abs(u)**2 for u in alt]
    # Purity of memory sites 0,1 after tracing sites 2,3.
    purity=sum(abs(sum(v[t+i]*v[t+j].conjugate() for t in range(0,len(v),4)))**2
               for i in range(4) for j in range(4))
    result={'first_pair_purity':purity,'reversed_TV':tv(p,rev),
            'arm_TV':tv(p,[abs(u)**2 for u in logical(x,y,gamma,L,-1)])}
    for mode in ('bridge','cut','deph'):
        result[mode+'_TV']=tv(p,projector_control(*cfg,mode))
    need(purity<1-1.e-6 and min(result.values())>1.e-6,'Missing interference witness')
    return result


def check():
    manifest=json.loads((HERE/'manifest.json').read_text())
    compiler=runpy.run_path(str(HERE/'build.py'))['circuit']
    worst=normerr=leak=0.;details=[]
    for item in manifest:
        name=item['file'];src=(HERE/name).read_bytes()
        need(hashlib.sha256(src).hexdigest()==item['sha256'],'Source hash '+name)
        cfg={k:v for k,v in item.items() if k not in ('file','sha256')}
        need(src==compiler(**cfg).encode('ascii'),'Source mismatch '+name)
        code=src.decode('ascii')
        ports=cfg.pop('ports',True)
        a=logical(**cfg);b=physical(code);N=len(a)
        need(len(b)==(4 if ports else 1)*N,'Port size')
        err=error(a,b[:N]);worst=max(worst,err)
        leak=max(leak,sum(abs(z)**2 for z in b[N:]))
        normerr=max(normerr,abs(1.-sum(abs(z)**2 for z in b)))
        counts=Counter(v.split()[0].split('(')[0] for v in code.splitlines()[4:])
        details.append(dict(file=name,counts=dict(counts),max_error=err))
    need(max(worst,normerr,leak)<1.e-11,'Compiled circuit disagreement')
    return dict(count=len(manifest),max_error=worst,norm_error=normerr,port_leakage=leak,
                masks=mask_checks(),controls=control_checks(),witness=witness(),details=details)


if __name__=='__main__':
    record=check()
    print({k:v for k,v in record.items() if k!='details'})
    path=HERE/'verified.json'
    if '--save' in sys.argv:path.write_text(json.dumps(record,indent=1)+'\n')
    else:
        ref=json.loads(path.read_text())
        need(record['count']==ref['count'],'Circuit count')
        for k,v in record['witness'].items():need(abs(v-ref['witness'][k])<1e-10,'Witness '+k)
        for a,b in zip(record['details'],ref['details'],strict=True):
            need(a['file']==b['file'] and a['counts']==b['counts'],'Gate resource mismatch')

    fitted=json.loads((HERE/'fitted.json').read_text())
    compiler=runpy.run_path(str(HERE/'build.py'))['circuit']
    worst=0.
    for item in fitted:
        source=(HERE/item['name']).read_text()
        params=[item[k] for k in ['x','y','gamma','L','s','masks']]
        need(compiler(*params)==source and source.count('cx ')==item['cx'],'Fitted program mismatch')
        expected=logical(*params)
        actual=physical(source)
        worst=max(worst,error(expected,actual[:len(expected)]),max(map(abs,actual[len(expected):])))
    need(worst<1.e-11 and len(fitted)==30,'Fitted replay')
    print('Fitted programs',len(fitted),'maximum error',worst)
