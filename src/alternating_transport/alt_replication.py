"""Replicate the eight-row comparison on the remaining 180 datasets, with rules unchanged."""
from alt_wide import *
def evaluate8(r):
    grid,X,ids,p,w=prep(r)
    s,l=fitted(r['n'],'transfer8')
    rows=data(ids,r,False)
    q=freq(grid,s,rows,r['seed']+1390259)/B
    return dict(seed=r['seed'],value=float(score(blend(p,q,l),w)))
def load(name):return json.loads(Path('alt_'+name+'.json').read_text())
def summary(other):
    w=[r for r in load('study')['rows'] if not r['case'].startswith('sign')]
    deph={r['seed']:r['deph8'] for r in load('confirm')['rows']}
    pilot={r['seed']:r['res']['transfer8'] for r in load('wide')}
    confirm={r['seed']:r['value'] for r in other}
    assert len(pilot)==60 and len(confirm)==180 and set(pilot).isdisjoint(confirm)
    whole=pilot|confirm
    for r in w:r['res'].update(coh8=whole[r['seed']],deph8=deph[r['seed']])
    for label,z in [('initial',pilot),('replication',confirm),('combined',whole)]:
        rows=[r for r in w if r['seed'] in z];print(label,len(rows))
        for k in ['coh8','deph8','coh4','pilot','spectral','perm']:
            print(k,avg(rows,k),interval(rows,'coh8',k),sum(r['res']['coh8']<r['res'][k] for r in rows))
        for n in ds.SIZES:
            sub=[r for r in rows if r['n']==n]
            print(n,avg(sub,'coh8'),avg(sub,'deph8'),interval(sub,'coh8','deph8'))
    return w
if __name__=='__main__':
    file=Path('alt_replication.json');st=time.time()
    if '--read' in sys.argv:summary(load('replication'))
    else:
        done={r['seed'] for r in subset()};values=[]
        with ProcessPoolExecutor(int(os.environ.get('ALT_WORKERS','14'))) as pool:
            for i,r in enumerate(pool.map(evaluate8,(r for r in records(False) if not r['case'].startswith('sign') and r['seed'] not in done))):
                values.append(r)
                if (i+1)%12==0:print(i+1,round(time.time()-st,2),flush=True)
        if '--save' in sys.argv:file.write_text(json.dumps(values))
        else:
            for v,r in zip(values,load('replication'),strict=True):assert r['seed']==v['seed'] and abs(r['value']-v['value'])<1e-8
        summary(values)
