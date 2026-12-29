"""Turn ordinary scaled CSV rows into a logical circuit and decode its counts offline."""
import sys, json, argparse
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent/'three_sample'))
import tri
from tri_gate.build import circuit

def make(X,bits,order=None):
    grid,x,r=tri.setup(X,bits,'coh')
    s=tri.source(grid,x)
    scores=tri.features(s,r.tau)
    z,ph,k=tri.inputs(s,r,scores)
    if order is not None:
        # Pin a reported circuit's site order when tiny tied coefficients change rank.
        if len(order)!=len(k) or len(set(order))!=len(k) or any(type(w)!=int or not 1<=w<grid.M for w in order):
            raise ValueError('Supply unique, nonconstant Walsh addresses for each active qubit')
        index={int(mode):i for i,mode in enumerate(s[3])}
        k=np.array([index[mode] for mode in order])
        z,ph=scores['f'][k],r.lam*scores[r.phase][k]
    code=circuit(z,ph,r.g,r.d,r.R)
    saved={'cells':grid.M,'rows':len(x),'variables':grid.d,'bits':bits,
           'modes':s[3][k].tolist(),'feature_indices':k.tolist(),
           'walsh_root':s[1].tolist(),'mode_order':s[3].tolist(),
           'agreement':scores['f'].tolist(),'base':r.base,'gain':r.gain}
    return code,saved

def decode(saved,counts):
    k=np.asarray(saved['feature_indices'])
    if not isinstance(counts,dict) or not counts:
        raise ValueError('Supply a JSON object with terminal counts')
    z=np.zeros(len(k))
    for label,n in counts.items():
        if len(label)!=len(k) or not set(label)<=set('01') or type(n)!=int or n<0:
            raise ValueError('Use binary strings with wire zero on the right, and nonnegative integer counts')
        z+=n*np.array([1-2*int(c) for c in label[::-1]])
    shots=sum(counts.values())
    if shots<=0:raise ValueError('Zero observations of the circuit')
    y=np.array(saved['agreement'])
    y[k]=z/shots
    # The original decoder's capped budget projection, using NumPy bisection.
    y*=saved['gain']
    lo,hi=-y.max(),1-y.min()
    for _ in range(64):
        mid=(lo+hi)*.5
        if np.clip(y+mid,0,1).mean()<saved['base']:lo=mid
        else:hi=mid
    h=np.ones(saved['cells'])
    h[saved['mode_order']]=np.clip(y+(lo+hi)*.5,0,1)
    q=tri.walsh(h*saved['walsh_root'])**2
    return q/q.sum()

if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    sub=cli.add_subparsers(dest='action',required=True)
    enc=sub.add_parser('encode')
    enc.add_argument('csv',type=Path)
    enc.add_argument('--bits',type=int,required=True)
    enc.add_argument('--modes',type=Path,help='Optional saved list of active Walsh addresses in wire order')
    enc.add_argument('--output',type=Path,required=True)
    dec=sub.add_parser('decode')
    dec.add_argument('state',type=Path)
    dec.add_argument('counts',type=Path)
    args=cli.parse_args()
    if args.action=='encode':
        x=np.loadtxt(args.csv,delimiter=',',ndmin=2)
        order=json.loads(args.modes.read_text()) if args.modes else None
        code,state=make(x,args.bits,order)
        args.output.mkdir(exist_ok=True,parents=True)
        (args.output/'circuit.qasm').write_text(code)
        (args.output/'state.json').write_text(json.dumps(state))
        print(len(x),'rows,',x.shape[1],'variables,',len(state['modes']),'qubits,',code.count('cx '),'CX gates')
    else:
        state=json.loads(args.state.read_text())
        q=decode(state,json.loads(args.counts.read_text()))
        print(json.dumps({'mass':q.tolist(),'height':(q*len(q)).tolist()},indent=2))
