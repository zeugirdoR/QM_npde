"""A causal comparison of two equal-cost programs and a fit learned from synthetic observations."""
from pathlib import Path
import json,numpy as np
from roots import Grid
import sectors as st,model as m,sector_gates as gates,device,truth
def simulate(g,code,name):
    Path(name+'.qasm').write_text(code)
    p,state=device.simulate(code)
    assert max(state)<g.M**2 and abs(sum(p)-1)<1.e-11
    ids=gates.decode(g,np.arange(g.M**2));q=np.bincount(ids,weights=p,minlength=g.M)
    inv=gates.gatecounts(code)
    return p,q,dict(wires=inv['wires'],gates=sum(inv['counts'].values()),counts=inv['counts'])
def main():
    g=Grid(2,2);D=g.M;i=np.arange(g.M);x=i%4;y=i//4
    co=np.cos(np.pi*x/2).round(12)
    u=(5+3*(-1.)**x)*(4+2*np.cos(np.pi*y/2).round(12))
    v=(5+4*co)*(5+3*(-1.)**y)
    s=u/np.linalg.norm(u);b=v/np.linalg.norm(v)
    f=st.learn(g,s,b).build(s)
    out=dict(pilot_counts=(u*u).tolist(),target_counts=(v*v).tolist())
    for tag,times,momentum in [('sector_transfer',[.5,.5],True),('sector_echo',[.5,-.5],True),('sector_positive',[1.],False),('sector_negative',[-1.],False)]:
        planes=sum([f.planes(t) for t in times],[])
        code=gates.compile(g,s,planes,momentum=momentum)
        p,q,inv=simulate(g,code,tag)
        # Independent full two-register gate operation using dense product projectors.
        T=np.outer(s,s)
        for P,Q,R,angle in planes:
            w=T@R
            a=P@w;b0=Q@w;c=np.cos(angle)-1;z=np.sin(angle)
            T+=np.outer(P*(c*a+z*b0)+Q*(c*b0-z*a),R)
        sv=np.linalg.svd(T,compute_uv=False)
        if momentum:
            F=np.array([m.fwd(g,v0) for v0 in np.eye(g.M)]).T
            T=F@T@F.conj().T
        else:T-=2*np.outer(T@f.d,f.d)
        assert max(abs(abs(T.T.ravel())**2-p))<1.e-11
        out[tag]=dict(inv=inv,decoded=q.tolist(),contrast=float(co@q),
                      odd=float(q[1::2].sum()),second_singular=float(sv[1]))
        print(tag,inv['wires'],inv['gates'],'observable',out[tag]['odd' if momentum else 'contrast'],'second Schmidt coefficient',sv[1])
    assert out['sector_transfer']['odd']>.1 and out['sector_echo']['odd']<1.e-12
    assert out['sector_transfer']['inv']==out['sector_echo']['inv']
    assert out['sector_positive']['inv']==out['sector_negative']['inv']
    rng=np.random.default_rng(874443);X=truth.data('mixture',g,2048,39741)
    qideal=st.fit(g,X)
    def reply(code,L):
        p,q,inv=simulate(g,code,'sector_density')
        assert max(abs(qideal-q))<1.e-11
        print('sector_density',inv,'max cell error',max(abs(qideal-q)),'shots',L)
        ids=gates.decode(g,np.arange(D*D))
        counts=np.bincount(ids,weights=rng.multinomial(L,p/p.sum()),minlength=D).astype(np.int64)
        out['sector_density']=dict(inv=inv,law=q.tolist(),counts=counts.tolist(),N=len(X),seed=39741,case='mixture')
        return counts
    sampled=st.fit(g,X,reply)
    assert abs(sum(sampled)-1)<1.e-12
    Path('witness.json').write_text(json.dumps(out,indent=2))
if __name__=='__main__':main()
