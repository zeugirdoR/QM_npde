"""Nonuniform open-chain stream circuit, explicit state and canonical MPS checks."""
import os
for name in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):
    os.environ[name]='1'
import numpy as np
from time import perf_counter
from pathlib import Path
from math import sin,cos,sqrt,factorial
import json

def streams(n=64):
    assert n%2==0
    return {'ones':np.ones(n,int),'alternating':np.arange(n)%2,
            'grouped':np.repeat([0,1],n//2),
            'biased':(np.random.default_rng(771927).random(n)<.73).astype(int)}

def strengths(K):
    # Deterministic, open, bounded and not permutation-invariant.
    return .4+.75*((17*np.arange(K-1)+5)%31)/30.

def rotation(z,L):
    a=-(2*int(z)-1)/(2*L)
    return np.array([[cos(a),-sin(a)],[sin(a),cos(a)]])

def entropy(s):
    p=s**2;p=p[p>0];p/=p.sum()
    return float(-p@np.log2(p))

def dense(K,bits,start=0):
    # Independent implementation. Site 0 is most significant.
    L=len(bits)+1
    x=np.arange(1<<K)
    residues=1.-2*((x[:,None]>>np.arange(K-1,-1,-1))&1)
    zz=strengths(K+start)[start:]
    phase=np.exp((-1j/L)*((residues[:,:-1]*residues[:,1:])@zz))
    v=np.ones(1<<K,dtype=complex)/sqrt(1<<K)
    for z in bits:
        R=rotation(z,L)
        for j in range(K):
            a=v.reshape(1<<j,2,-1)
            a[...]=R@a
        v*=phase
    p=abs(v)**2
    assert abs(p.sum()-1)<1.e-10
    s=np.linalg.svd(v.reshape(1<<(K//2),-1),compute_uv=False)
    return v,p@residues,entropy(s)

def evolve(K,bits,cap):
    # Mixed canonical form, center initially at site 0, then sweeps alternate.
    L=len(bits)+1
    signs=np.array([[1.,-1.],[-1.,1.]])
    phases=np.exp((-1j/L)*strengths(K)[:,None,None]*signs)
    tensors=[np.full((1,2,1),1/sqrt(2),complex) for _ in range(K)]
    bound=0.;lost=0.;normerr=0.;peak=1
    for t,z in enumerate(bits):
        R=rotation(z,L)
        for j,A in enumerate(tensors):
            tensors[j]=R@A
        forward=t%2==0
        for j in (range(K-1) if forward else range(K-2,-1,-1)):
            A,B=tensors[j:j+2];l,m,r=A.shape[0],A.shape[-1],B.shape[-1]
            state=(A.reshape(2*l,m)@B.reshape(m,2*r)).reshape(l,2,2,r)
            state*=phases[j][None,:,:,None]
            u,s,v=np.linalg.svd(state.reshape(2*l,2*r),full_matrices=False)
            q=min(cap,max(1,int(np.count_nonzero(s>np.finfo(float).eps*max(l,r)*2*s[0]))))
            mass=float(s@s);normerr=max(normerr,abs(mass-1))
            tail=float(s[q:]@s[q:])/mass
            lost+=tail;bound+=sqrt(tail)
            sv=s[:q]/sqrt(s[:q]@s[:q]);peak=max(peak,q)
            if forward:
                tensors[j]=u[:,:q].reshape(l,2,q)
                tensors[j+1]=(sv[:,None]*v[:q]).reshape(q,2,r)
            else:
                tensors[j]=(u[:,:q]*sv).reshape(l,2,q)
                tensors[j+1]=v[:q].reshape(q,2,r)
    assert normerr<1.e-9
    return tensors,dict(bond=peak,discarded=lost,tv_bound=min(1.,bound),norm_error=normerr)

def observables(tensors,steps):
    # For an even number of layers, the terminal canonical center is site 0.
    # Reverse and transpose if the number is odd. No truncation in this sweep.
    a=list(tensors) if steps%2==0 else [x.transpose(2,1,0) for x in reversed(tensors)]
    Z=[];ent=[]
    for k,B in enumerate(a):
        p=(abs(B)**2).sum(axis=(0,2))
        assert abs(p.sum()-1)<1.e-9
        Z.append(p[0]-p[1])
        if k+1<len(a):
            u,s,v=np.linalg.svd(B.reshape(-1,B.shape[2]),full_matrices=False)
            ent.append(entropy(s))
            a[k+1]=((s[:,None]*v)@a[k+1].reshape(B.shape[-1],-1)).reshape(len(s),2,-1)
    if steps%2:Z=Z[::-1];ent=ent[::-1]
    return np.array(Z),np.array(ent)

def expand(tensors):
    A=np.ones((1,1),complex)
    for B in tensors:
        A=(A@B.reshape(B.shape[0],-1)).reshape(-1,B.shape[2])
    return A.ravel()

def local_bound(n,radius):
    return min(2.,2*(4*1.15*(n/(n+1)))**(radius+1)/factorial(radius+1))

def run():
    records=[]
    print('K  n name ones cap peak  mean_Z  central_entropy  max_entropy  TV_bound  direct_TV  abs_mean_error  max_Z_error  max_entropy_error  MPS_s',flush=True)
    for K in (4,8,12,14,32,64,128):
        for name,bits in streams().items():
            direct=K<=14
            if direct:ref,Zref,Sref=dense(K,bits)
            batch=[]
            for cap in (16,8,4,2):
                t=perf_counter()
                A,stats=evolve(K,bits,cap)
                Z,ent=observables(A,len(bits));elapsed=perf_counter()-t
                if cap==16:
                    if not direct:Zref=Z
                    entref=ent
                slot=dict(K=K,n=len(bits),stream=name,ones=int(sum(bits)),cap=cap,**stats,
                          mean_Z=float(Z.mean()),central_entropy=ent[K//2-1],max_entropy=max(ent),
                          single_Z_error=float(max(abs(Z-Zref))),mean_error=float(abs(Z.mean()-Zref.mean())),
                          entropy_error=float(abs(ent[K//2-1]-Sref)) if direct else float(max(abs(ent-entref))),
                          mps_seconds=elapsed)
                if direct:
                    v=expand(A)
                    slot.update(tv=float(.5*np.sum(abs(abs(v)**2-abs(ref)**2))),
                                H=float(np.linalg.norm(abs(v)-abs(ref))/sqrt(2.)),
                                max_prob_error=float(max(abs(abs(v)**2-abs(ref)**2))),
                                exact_mean=float(Zref.mean()),exact_central_entropy=float(Sref))
                    assert slot['tv']<=slot['tv_bound']+5.e-11
                    assert slot['single_Z_error']<=2*slot['tv']+5.e-11
                else:
                    assert slot['single_Z_error']<=2*(slot['tv_bound']+batch[0]['tv_bound'] if batch else slot['tv_bound'])+5.e-10
                batch.append(slot);records.append(slot)
                print(K,len(bits),name,int(sum(bits)),cap,slot['bond'],
                      '%.9f %.8f %.8f %.3g'%(slot['mean_Z'],slot['central_entropy'],slot['max_entropy'],slot['tv_bound']),
                      ('%.3g'%slot['tv']) if direct else 'NA',
                      '%.3g %.3g %.3g %.4f'%(slot['mean_error'],slot['single_Z_error'],slot['entropy_error'],elapsed),flush=True)
            Path('broken.json').write_text(json.dumps(records,indent=1))
    return records

def report(rows):
    print('Summary over four deterministic stream examples per K. Entropies in bits.')
    print('K cap max_peak max_bound max_TV max_H max_meanZ_error max_localZ_error max_entropy max_Serr')
    for K in sorted({r['K'] for r in rows}):
        for cap in [2,4,8,16]:
            q=[r for r in rows if r['K']==K and r['cap']==cap]
            print(K,cap,*[('%.5g'%max(y[k] for y in q)) if k in q[0] else '-' for k in
                          ['bond','tv_bound','tv','H','mean_error','single_Z_error','max_entropy','entropy_error']])
    print('All simulation seconds for MPS',sum(x['mps_seconds'] for x in rows))
    print('Largest norm drift before truncation',max(x['norm_error'] for x in rows))
    print('Local Z window bounds at n=64 and all n')
    for r in [12,15,17,19,21,23]:
        print(r,local_bound(64,r),min(2.,2*4.6**(r+1)/factorial(r+1)))
    assert len(rows)==112 and all(y['norm_error']<1.e-9 for y in rows)
    cap8=[x for x in rows if x['cap']==8]
    for k in ['tv','H','mean_error','single_Z_error','tv_bound','max_prob_error','entropy_error']:
        print('cap=8 maximum',k,max(r[k] for r in cap8 if k in r))
if __name__=='__main__':
    import sys
    rows=json.loads(Path('broken.json').read_text()) if '--summary' in sys.argv else run()
    report(rows)
