"""Independent angle-series and probability propagation and QASM cross-checks."""
from ho_models import *
from ho_structure import haar
from il_verify import pairlist
import dynamic as dy, json,math
def pairs(m,code):
    p=list(pairlist(m,abs(code)==2))
    return p[::-1] if code<0 else p
def exact(x,path,prob):
    m=len(x).bit_length()-1;z=x.ravel().copy()
    if prob:z=z*z
    for code,t in path:
        c,s=np.cos(t),np.sin(t)
        if prob:c,s,d=c*c,s*s,s*s
        else:d=-s
        for i,j in pairs(m,code):
            z[i],z[j]=c*z[i]+d*z[j],s*z[i]+c*z[j]
    return z.reshape(x.shape)
def poly(x,path,L=4):
    m=len(x).bit_length()-1;v=np.zeros((L+1,x.size));v[0]=x.ravel()
    for code,t in path:
        for a,b in pairs(m,code):
            old=v[:,a]+1j*v[:,b];z=old.copy()
            for k in range(1,L+1):z[k:]+=old[:-k]*(1j*t)**k/math.factorial(k)
            v[:,a],v[:,b]=z.real,z.imag
    return v.reshape(L+1,*x.shape)
def checks():
    rng=np.random.default_rng(6280105);err={}
    def check(k,x,y):err[k]=max(err.get(k,0.),float(np.max(abs(x-np.array(y)))))
    for m in range(2,7):
        for i in range(8):
            D=1<<m;r=np.sqrt(rng.dirichlet(np.ones(D)*2));y=rng.normal(size=(D,D));y/=np.linalg.norm(y)
            F=haar(r)
            C=il.Joint(hm.Data(dy.Frame(r),r,np.zeros_like(r)));C.x[:]=y
            t=rng.uniform(-.6,.6);path0=echo(t)
            for path in [path0,tri(t,(-1,1,-1))]:
                v=F@exact(y,path,False)
                check('exact',run(C,path),row(v,v))
                check('full dephasing',run(C,path,True),(F**2)@exact(y,path,True).sum(1))
                check('reversal',exact(exact(y,path,False),inv(path),False),y)
            seq=poly(y,echo(1.))
            k=local(y)
            check('first and second',seq[1:3],0.)
            check('cubic',seq[3],k)
            check('quartic',seq[4],quartic(y,k))
            q=(F@poly(y,tri(1.,(1,1,1)),3))
            if i<=2:
                terms=np.zeros((4,D))
                for s in SIGNS:
                    if s[0]*s[1]*s[2]<0:continue
                    a=F@poly(y,tri(1.,s),3)
                    for j in range(4):terms[j]+=sum(row(a[l],a[j-l]) for l in range(j+1))/4
                check('sign ensemble',terms[[0,2,3]],tri_poly(C));check('sign first',terms[1],0.)
    rng=np.random.default_rng(5911);data=rng.random((384,3));data[:,1]=(data[:,0]+.23*rng.normal(size=len(data)))%1.
    for name in ['echo_programs','ho_programs']:
        man=json.loads(Path(name,'manifest.json').read_text())
        for i,unit in enumerate(sg.split(Grid(3,1),data)):
            C=il.Joint(hm.history(unit,il.P));fold=man['folds'][i]
            for tag,prog in fold['programs'].items():
                path=echo(prog['angle']) if name=='echo_programs' else [(1+j%2,z) for j,z in enumerate(prog['angles'])]
                run(C,path)
                for bank,y in zip('AB',C.marginal()):
                    check(name+' '+bank,y,fold['laws'][bank][tag] if name=='echo_programs' else prog[bank])
    print('40 joint states, 15 sign-series checks, 32 compiled programs.')
    for k,e in err.items():
        print(k,e)
        assert e<2.e-12
if __name__=='__main__':checks()
