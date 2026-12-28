"""Emit the 60-wire test and reproduce one full fit from raw bit strings."""
from hyper_connected import *
def example():
    g,X,w,sd=data(0,256,0);r=fitted(len(X));x=angles(source(g,X),r).reshape(-1,4)
    rng=np.random.default_rng(sd+797304391)
    graphs=[Graph(x,4,r.phi,r.eta,i) for i in range(8)]
    words=np.array([graphs[t%8].draw(rng) for t in range(S)])
    grid,q=connected_decode(X,words)
    assert abs(H(q,w)-read('connected')[0]['res']['coh'])<1.e-12
    for i,reps,src in connected_programs(X):
        assert src.count('cx ')==1350 and src.count('measure ')==60 and reps==8
        path=Path('connected')/('connected_'+str(i)+'.qasm')
        if '--save' in sys.argv:
            path.parent.mkdir(exist_ok=True);path.write_text(src)
        else:assert path.read_text()==src
    print('8 connected programs generated and count-checked. H from all raw words',H(q,w))
if __name__=='__main__':example()
