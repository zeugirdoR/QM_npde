from guard_time import *
def data():
    db=read('retune');timing=[]
    ids={t['seed'] for t in read('time')['rows']}
    for r in db['rows']:
        if r['seed'] not in ids:continue
        g,X,W=ds.data(r);rule=Rule(**db['policy'][str(r['n'])]['deph'])
        points=np.random.default_rng(r['seed']+18227).random((1024,g.d));a=[]
        for i in range(4):
            t=time.perf_counter_ns();q=full_fit(g,X,rule,S,seed(r),'deph');v=model.query(g,q,points)
            dt=(time.perf_counter_ns()-t)/1e6
            if i:a.append(dt)
            else:assert np.isfinite(v).all() and abs(H(q,W.mean(0))-r['res']['fresh_deph'])<1e-10
        timing.append(dict(seed=r['seed'],times=dict(fresh_deph=a)))
    return timing
if __name__=='__main__':
    w=read('retune_time') if '--read' in sys.argv else data()
    if '--save' in sys.argv:Path('guard_retune_time.json').write_text(json.dumps(w))
    print(len(w),median(w,'fresh_deph'))
