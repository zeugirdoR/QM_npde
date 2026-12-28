"""Shot sensitivity, using independent count replicates on the original datasets."""
from twin_summary import *
S=[8,32,128,512];REPS=5
def checkrow(r):
    grid,X,W=ds.data(r);src=encode(grid,X);w=W.mean(0)
    result={};rng=np.random.default_rng(r['seed']+830415090)
    for key in ['coh','deph','no_mix','cut','bridge']:
        s=fitted(r['n'],key);x,y=pulses(src,s)
        exact,p=run(x,y,s.gamma,s.L,s.mode,0,full=True)
        if key=='deph':assert abs(exact.reshape(2,-1)-dephased_means(src,s)).max()<2e-12
        p/=p.sum(axis=-1,keepdims=True)
        p=np.maximum(0,p)
        result[key+'_ideal']=score(decode(src,s,exact.reshape(2,-1)),w)
        masks=(np.arange(1<<s.width)[:,None]>>np.arange(s.width))&1
        for shots in S:
            vals=[]
            for j in range(REPS):
                counts=rng.multinomial(shots,p)
                z=(counts@masks/shots).reshape(2,-1)
                vals.append(score(decode(src,s,z),w))
            result[key+str(shots)]=float(np.mean(vals))
    return dict(r,res=result)
def show(w):
    assert [q['seed'] for q in w]==[q['seed'] for q in rows()]
    for j in [*map(str,S),'_ideal']:
        print(j,*[avg(w,k+j) for k in ['coh','deph','no_mix','cut','bridge']],interval(w,'coh'+j,'deph'+j),interval(w,'coh'+j,'no_mix'+j))
if __name__=='__main__':
    f=Path('twin_shots.json')
    if '--read' in sys.argv:w=read('shots')
    else:
        with ProcessPoolExecutor(int(os.environ.get('TWIN_WORKERS','11'))) as pool:
            w=list(pool.map(checkrow,[r for r in records(False) if not r['case'].startswith('sign')]))
        if '--save' in sys.argv:f.write_text(json.dumps(w))
        else:
            for r,v in zip(w,read('shots'),strict=True):assert r['seed']==v['seed'] and max(abs(r['res'][k]-v['res'][k]) for k in r['res'])<1e-8
    show(w)
