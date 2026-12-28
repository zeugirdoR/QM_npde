"""Execute gate decompositions, cross-check independent phase sums, measure witnesses."""
from math import sin,cos,prod,sqrt
from cmath import exp
from pathlib import Path
import re,sys,json,hashlib,runpy
from collections import Counter
HERE=Path(__file__).resolve().parent


def need(condition,why):
    if not condition:
        raise RuntimeError(why)


def physical(source):
    """Primitive gate interpreter for the compiler output, before terminal measurements."""
    lines=source.splitlines()
    n=int(re.fullmatch(r'qreg q\[(\d+)\];',lines[2]).group(1))
    need(lines[:4]==['OPENQASM 2.0;','include "qelib1.inc";',f'qreg q[{n}];',f'creg c[{n}];'],'Unexpected header')
    need(lines[-n:]==[f'measure q[{i}] -> c[{i}];' for i in range(n)],'Measurements')
    N=1<<n
    v=[0j]*N
    v[0]=1.
    for line in lines[4:-n]:
        cnot=re.fullmatch(r'cx q\[(\d+)\],q\[(\d+)\];',line)
        if cnot:
            i,j=map(int,cnot.groups())
            need(i!=j and i<n and j<n,'Control and target')
            a,b=1<<i,1<<j
            for x in range(N):
                if x&a and not x&b:
                    v[x],v[x|b]=v[x|b],v[x]
            continue
        gate=re.fullmatch(r'(ry|u1|h|z|sdg)(?:\(([-+0-9.eE]+)\))? q\[(\d+)\];',line)
        need(gate is not None,'Unexpected gate '+line)
        op,t,i=gate.groups()
        i=int(i)
        need(i<n and (t is not None)==(op in ('ry','u1')),'Gate argument')
        s=1<<i
        if op in ('ry','h'):
            if op=='ry':
                a=d=cos(float(t)/2)
                c=sin(float(t)/2)
                b=-c
            else:
                a=b=c=sqrt(.5)
                d=-a
            for start in range(0,N,2*s):
                for x in range(start,start+s):
                    u,w=v[x],v[x+s]
                    v[x],v[x+s]=a*u+b*w,c*u+d*w
        else:
            p=exp(1j*float(t)) if op=='u1' else {'sdg':-1j,'z':-1.}[op]
            for start in range(s,N,2*s):
                for x in range(start,start+s):
                    v[x]*=p
    return v


def logical(theta,k,edges,mask=0):
    """One diagonal phase per basis label, including all Y basis changes, then a Walsh transform."""
    n=len(theta)
    N=1<<n
    v=[1.]
    for t in theta:
        v=[a*cos(t/2) for a in v]+[a*sin(t/2) for a in v]
    hubs=sum(1<<j for j in range(0,n,k))
    terms=[((1<<i)|(1<<j),p) for i,j,p in edges]
    for x in range(N):
        phase=sum(p for q,p in terms if (x&q)==q)
        v[x]*=exp(1j*phase)*(-1j)**((x&hubs).bit_count())*(-1)**((x&mask).bit_count())/sqrt(N)
    step=1
    while step<N:
        for start in range(0,N,step*2):
            for j in range(start,start+step):
                a,b=v[j],v[j+step]
                v[j],v[j+step]=a+b,a-b
        step*=2
    return v


def groups(v,k):
    n=len(v).bit_length()-1
    m=n//k
    p=[0.]*(1<<m)
    for x,t in enumerate(v):
        word=sum(((((x>>(j*k))&((1<<k)-1)).bit_count())&1)<<j for j in range(m))
        p[word]+=abs(t)**2
    return p


def mean(p,a=0):
    return sum(v*(-1 if (x>>a)&1 else 1) for x,v in enumerate(p))


def tv(p,q):
    return sum(abs(x-y) for x,y in zip(p,q,strict=True))/2


def witness(cfg):
    theta,k,edges=[cfg[j] for j in ('theta','k','edges')]
    v=logical(theta,k,edges)
    u=logical(theta,k,[e for e in edges if e[0]//k==e[1]//k])
    w=logical(theta,k,[])
    block=1<<k
    def reduced_purity(wave):
        return sum(abs(sum(wave[a+i]*wave[a+j].conjugate()
                           for a in range(0,len(wave),block)))**2
                   for i in range(block) for j in range(block))
    p,q,r=map(lambda a:groups(a,k),(v,u,w))
    independent=[prod((1+(-1)**((x>>a)&1)*mean(p,a))/2 for a in range(len(theta)//k)) for x in range(len(p))]
    missing=[]
    for i in range(k):
        alt=theta[:]
        alt[i]=0.
        missing.append(mean(groups(logical(alt,k,edges),k)))
    got=dict(first_parity=mean(p),first_stars=mean(q),first_empty=mean(r),
             purity_first_block=reduced_purity(v),purity_stars=reduced_purity(u),
             max_abs_missing_write=max(map(abs,missing)),tv_product=tv(p,independent),
             tv_remove_cross=tv(p,q),tv_uniform=tv(p,[1/len(p)]*len(p)))
    need(abs(got['first_parity'])>.01 and abs(got['first_stars'])>.01 and abs(got['first_empty'])<1e-12,'Readout response')
    need(got['max_abs_missing_write']<1e-12 and got['purity_first_block']<.99,'Many-body witness')
    need(abs(got['purity_stars']-1)<1.e-11 and min(got['tv_product'],got['tv_remove_cross'])>1.e-5,'Group dependence')
    return got



def overlap(cfg,compiler):
    """Eight fixed signs, six overlapping products and a replicated weak-pulse expansion."""
    theta,k,edges=[cfg[j] for j in ('theta','k','edges')]
    pairs=[(a,b) for a in range(3) for b in range(3) if a!=b]
    sites=[[4*a,4*a+2,4*b+1,4*b+3] for a,b in pairs]
    supports=[sum(1<<i for i in inds) for inds in sites]
    def collect(eps,keep=True):
        vals=[0.]*len(pairs)
        for code in range(8):
            signs=[1-2*((code>>r)&1) for r in range(3)]
            ed=[(i,j,t*signs[j%k-1]) for i,j,t in edges if keep or i//k==j//k]
            if keep and eps==1:
                label='witness' if code==0 else f'witness_s{code}'
                src=(HERE/(label+'.qasm')).read_text()
                need(compiler(theta,k,ed)==src,'Sign program')
                v=physical(src)
            else:
                v=logical([eps*t for t in theta],k,ed)
            p=[abs(t)**2 for t in v]
            for r,q in enumerate(supports):
                vals[r]-=prod(signs)*sum(t*(-1 if (x&q).bit_count()&1 else 1)
                                        for x,t in enumerate(p))/8
        return vals
    full=collect(1.)
    # Extrapolate the even power series signal(h)/h^4 to zero. 
    def extrapolate(keep):
        table=[[v/(h**4) for v in collect(h,keep)] for h in (.25,.125,.0625,.03125)]
        for j in range(1,4):
            d=4**j
            table=[[(d*b-a)/(d-1) for a,b in zip(x,y)] for x,y in zip(table,table[1:])]
        return table[0]
    pred=[sin(.74)*sin(.41)**2/8*prod(theta[i] for i in idx) for idx in sites]
    inferred=extrapolate(True)
    isolated=extrapolate(False)
    err=max(abs(a-b) for a,b in zip(pred,inferred))
    missing=max(map(abs,isolated))
    need(max(err,missing)<1e-7 and min(map(abs,pred))>1.e-4,'Projected fourth-order response')
    return dict(ordered_pairs=pairs,sites=sites,finite_mean=full,coefficients=pred,
                extrapolated=inferred,coefficient_error=err,stars_coefficient_abs=missing)


def check():
    compiler=runpy.run_path(str(HERE/'build.py'))['circuit']
    manifest=json.loads((HERE/'manifest.json').read_text())
    details=[]
    err=drift=maskerr=phaseerr=0.
    exhaustive=0
    for item in manifest:
        name=item['file']
        code=(HERE/name).read_text()
        cfg={k:item[k] for k in ('theta','k','edges','mask')}
        need(code==compiler(**cfg) and hashlib.sha256(code.encode()).hexdigest()==item['sha256'],'Source mismatch '+name)
        a=physical(code)
        b=logical(**cfg)
        e=max(abs(u-v) for u,v in zip(a,b,strict=True))
        err=max(err,e)
        drift=max(drift,abs(1-sum(abs(z)**2 for z in a)))
        counts=dict(Counter(v.split()[0].split('(')[0] for v in code.splitlines()[4:]))
        n=len(cfg['theta'])
        nedges=sum(phase!=0 for i,j,phase in cfg['edges'])
        need(counts.get('cx',0)==2*nedges and counts.get('u1',0)==3*nedges and counts['measure']==n,'Resources')
        details.append(dict(file=name,counts=counts,max_error=e))
        if name=='witness.qasm':
            wit=witness(cfg)
            projected=overlap(cfg,compiler)
        if cfg['mask']:
            zero=logical(**dict(cfg,mask=0))
            phaseerr=max(phaseerr,max(abs(z-zero[x^cfg['mask']]) for x,z in enumerate(a)))
        if name in ('m1_k2_coh.qasm','m2_k2_coh.qasm','m2_k3_coh.qasm','m2_k4_coh.qasm'):
            N=len(a)
            dist=[0.]*N
            for m in range(N):
                masked=physical(compiler(**dict(cfg,mask=m)))
                exhaustive+=1
                for x,z in enumerate(masked):
                    dist[x]+=abs(z)**2/N
            maskerr=max(maskerr,max(abs(p-1/N) for p in dist))
    need(max(err,drift,phaseerr,maskerr)<1e-11,'Gate verification')
    return dict(count=len(details),max_error=err,norm_error=drift,mask_amplitude_error=phaseerr,
                mask_paths=exhaustive,dephased_error=maskerr,witness=wit,overlap=projected,details=details)


if __name__=='__main__':
    rec=check()
    print({k:v for k,v in rec.items() if k!='details'})
    path=HERE/'verified.json'
    if '--save' in sys.argv:
        path.write_text(json.dumps(rec,indent=1)+'\n')
    else:
        saved=json.loads(path.read_text())
        for k in ("finite_mean","coefficients"):
            need(max(abs(u-v) for u,v in zip(rec["overlap"][k],saved["overlap"][k],strict=True))<1.e-11,"Projection disagreement")
        for k,v in rec['witness'].items():
            need(abs(v-saved['witness'][k])<1.e-11,'Witness mismatch '+k)
        need(rec['count']==saved['count'] and rec['mask_paths']==saved['mask_paths'],'Case count')
        for u,v in zip(rec['details'],saved['details'],strict=True):
            need(u['counts']==v['counts'] and u['file']==v['file'],'Resourced differently')
    fitted=json.loads((HERE/'fitted.json').read_text())
    compiler=runpy.run_path(str(HERE/'build.py'))['circuit']
    worst=0.
    for item in fitted:
        cfg=item['config']
        src=(HERE/item['file']).read_text()
        need(src==compiler(**cfg),'Fitted source')
        need(src.count('cx ')==54,'Fitted CX count')
        worst=max(worst,max(abs(a-b) for a,b in zip(physical(src),logical(**cfg),strict=True)))
    need(worst<1e-11 and len(fitted)==27,'Fitted program mismatch')
    print('Fitted programs',len(fitted),'maximum error',worst)
