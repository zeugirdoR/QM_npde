from stress import *
def suffix(K,gain,p,R,pure=False):
    """Expected right-site quadrature after the last R steps, starting maximally mixed. Exact for the specified replacement at time K-R."""
    assert 1<=R<=K and (not pure or R==K)
    N=1<<R
    rho=(np.ones((N,N)) if pure else np.eye(N))/N
    for t in range(K-R,K):
        W,E,r=plan(K,gain)[t];new=np.zeros_like(rho,dtype=complex)
        for bit,prob in ((0,1-p),(1,p)):
            A=rho
            if t%2 or R==K:
                a=reset_vector(bit,t);bath=np.outer(a,a.conj())
                if t%2:
                    reduced=np.trace(rho.reshape(N//2,2,N//2,2),axis1=1,axis2=3)
                    reset=np.kron(reduced,bath)
                else:
                    reduced=np.trace(rho.reshape(2,N//2,2,N//2),axis1=0,axis2=2)
                    reset=np.kron(bath,reduced)
                A=(1-r)*rho+r*reset
            U=np.ones((1,1),complex)
            for u in W[bit,-R:]:U=np.kron(U,u)
            for j in range(R-1):
                U.reshape(-1,4,1<<(R-j-2),N)[:]*=E[K-R+j].reshape(1,4,1,1)
            new+=prob*(U@A@U.conj().T)
        rho=new
    assert abs(np.trace(rho)-1)<1e-10
    return float((2*np.trace(rho[1::2,::2])*np.exp(-1j*phi)).real)

def summarize():
    data=json.loads(Path('records.json').read_text());result=[]
    print('K gain S_mid F8 F16 | center contrast ± SE, edge contrast ± SE, ensemble center, ensemble edge | path RMSE center+edge | endpoint R=4, R=6, R=8 contrasts')
    for case in data['cases']:
        K,g=case['K'],case['gain']
        def get(key):return np.array([[r[key] for r in pair] for pair in case['rows']])
        A=get('exact');H=get('ent').mean((0,1));n=len(A)
        target=A.mean(axis=0)
        diff=A[:,1]-A[:,0]
        delta=diff.mean(axis=0);se=diff.std(axis=0,ddof=1)/sqrt(n)
        rms=np.sqrt((A*A).mean((0,1)))
        vals=[];prefix=[]
        for cap in case['caps']:
            M=get(str(cap));err=np.sqrt(((M-A)**2).mean((0,1)))
            d=M[:,1]-M[:,0]-diff
            vals.append(dict(cap=cap,rmse=err.tolist(),contrast_err=d.mean(axis=0).tolist(),se=(d.std(axis=0,ddof=1)/sqrt(n)).tolist()))
        for radius in (4,6,8):
            if radius>K:continue
            edge=[suffix(K,g,p,radius,pure=radius==K) for p in (.2,.8)]
            prefix.append(dict(R=radius,edge=edge,contrast=edge[1]-edge[0]))
        result.append(dict(K=K,gain=g,mean=target.tolist(),SE=(A.std(axis=0,ddof=1)/sqrt(n)).tolist(),
            delta=delta.tolist(),delta_SE=se.tolist(),rms=rms.tolist(),mps=vals,prefix=prefix,mid=H.tolist(),n=n))
        print('%2d %.2f %.3f %.3f %.3f | %+.4f ± %.4f  %+.4f ± %.4f  (%.3f,%.3f) (%.3f,%.3f) |'%(K,g,*H,delta[0],se[0],delta[1],se[1],*target[:,0],*target[:,1]),
              ' '.join('%d:(%.4f,%.4f)'%(q['cap'],*q['rmse'][:2]) for q in vals),'|',
              ' '.join('%+.4f'%x['contrast'] for x in prefix),flush=True)
    Path('summary.json').write_text(json.dumps(result,indent=2))
if __name__=='__main__':summarize()
