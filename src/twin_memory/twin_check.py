"""Checks independent of the main compiled probability and scheduling code."""
from twin_summary import *
from twin_gate import verify,build
import twin_sim
def checks():
    err=me=sample=0.;entries=shots=0
    rng=np.random.default_rng(149671)
    for w in [1,2,3,4,5,6,8]:
        for L in [1,2,4]:
            for gamma in [0.,pi/8,pi/4]:
                x,y=rng.uniform(-1.5,1.5,size=(2,w))
                y1=align(y.reshape(1,-1),gamma)[0]
                assert max(abs(y1-twin_sim.rotate(y,gamma)))<1e-12
                if L==4:x=x*L;y1=y1*L
                for mode in MODES if w<=4 else ['coh']:
                    v,p=run(x[None,:],y1[None,:],gamma,L,mode,0,full=True)
                    assert np.max(np.abs(p.sum(-1)-1))<1e-11
                    for i,s in enumerate([1,-1]):
                        ref=verify.projector_control(x,y1,gamma,L,s,mode) if mode!='coh' else np.abs(verify.logical(x,y1,gamma,L,s))**2
                        err=max(err,max(abs(p[i,0]-ref)))
                        entries+=len(ref)
                    if w<=4 and gamma>0.:
                        m=5000
                        v1,p1=run(x[None,:],y1[None,:],gamma,L,mode,m,rng.integers(1<<32),True)
                        assert np.all(abs(p-p1)<7*np.sqrt(p*(1-p).clip(0)/m)+7/m)
                        sample=max(sample,float(np.max(abs(p1-p))));shots+=m*2
                    if mode=='deph':
                        src=(np.tan(x/L if L==4 else x),np.tan(y))
                        z=dephased_means(src,Rule('deph',gamma,L,1.,True,width=w,extended=L==4))
                        me=max(me,float(abs(v.reshape(2,-1)-z).max()))
    assert max(err,me)<1e-11
    result=dict(entries=entries,shots=shots,prob_error=float(err),dephased_expectation_error=me,mc_max_error=sample)
    print(result);return result
def schedules(save):
    out=[];md=['# Fitted two-population programs','','These examples implement the first packet of four or eight Walsh modes in the first held-out four-dimensional chain dataset at each size. The two data ports are explicit. Angle arrays are listed in fitted.json. Generate all the packets with programs() from twin.py in the study archive. The physical replay checks below use ideal gates and terminal measurements. The dephased examples illustrate one mask schedule. Draw independent masks for each execution.','','| File | Rounds | Arm | Shots for this program | Qubits | CX gates |','|---|---:|---:|---:|---:|---:|']
    for n in ds.SIZES:
        r=next(q for q in records(False) if q['n']==n and q['case']=='chain')
        grid,X,W=ds.data(r)
        src=encode(grid,X)
        for key in ['coh','bridge','cut','deph','wide8']:
            s=fitted(n,key);x,y=pulses(src,s)
            gen=programs(X,grid.bits,key,SHOTS,seed(r));rng=np.random.default_rng(seed(r))
            for sg in (1,-1):
                for j in range(1 if key in ('coh','wide8') else SHOTS):
                    ix,side,reps,code=next(gen)
                    masks=build.draw_masks(s.width,s.L,s.mode,rng)
                    assert ix==0 and sg==side
                    if j:continue
                    name='fit_%s_%d_%s.qasm'%(key,n,'plus' if sg==1 else 'minus')
                    path=Path('twin_gate')/name
                    assert build.circuit(x[0],y[0],s.gamma,s.L,sg,masks)==code
                    if save:path.write_text(code)
                    else:assert path.read_text()==code
                    a=verify.physical(code);b=verify.logical(x[0],y[0],s.gamma,s.L,sg,masks)
                    N=len(b);err=max(max(abs(np.array(a[:N])-b)),max(map(abs,a[N:])))
                    assert err<1e-11
                    num=code.count('cx ')
                    assert num==s.L*(12*(s.width-1)+2*(np.count_nonzero(x[0])+np.count_nonzero(y[0])))
                    out.append(dict(name=name,x=x[0].tolist(),y=y[0].tolist(),s=sg,gamma=s.gamma,L=s.L,masks=masks,err=err,cx=num))
                    md.append('| %s | %d | %+d | %d | %d | %d |'%(name,s.L,sg,reps,s.width+2,num))
            if key in ('coh','deph','cut','bridge','wide8'):
                z,v=run(x,y,s.gamma,s.L,s.mode,SHOTS,seed(r),True)
                g,q=from_counts(X,np.rint(v*SHOTS),grid.bits,key)
                assert abs(q-decode(src,s,z.reshape(2,-1))).max()<1e-13
    if save:
        Path('twin_gate/fitted.json').write_text(json.dumps(out,indent=1))
        Path('twin_gate/FITTED.md').write_text('\n'.join(md)+'\n')
    else:assert Path('twin_gate/FITTED.md').read_text()=='\n'.join(md)+'\n'
    print(len(out),'fitted programs. Max error',max(q['err'] for q in out))
if __name__=='__main__':
    save='--save' in sys.argv
    z=checks();schedules(save)
    if save:Path('twin_check.json').write_text(json.dumps(z))
