"""Width extrapolation only. Use the first four held-out seeds per ordinary stratum."""
from alt_study import *
def subset():
    cnt=defaultdict(int)
    for r in records(False):
        k=(r['case'],r['n']);cnt[k]+=1
        if cnt[k]<=4 and not r['case'].startswith('sign'):yield r
def evaluate(r):
    s,l=fitted(r['n'],'transfer8')
    d=dict(transfer8=[asdict(s),l],same_deph8=[asdict(replace(s,mode='deph')),l],same_row8=[asdict(replace(s,mode='vertical_'+s.mode,c=0.)),l])
    for key in ['coh4','deph4','row4','pair','perm','walk']:d[key]=policy(r['n'])[key]
    return test((r,d,False))
def show(rows):
    assert [a['seed'] for a in rows]==[r['seed'] for r in subset()]
    for k in rows[0]['res']:print(k,avg(rows,k),interval(rows,'transfer8',k))
    for n in ds.SIZES:
        sub=[r for r in rows if r['n']==n]
        print(n,[(k,avg(sub,k)) for k in ['coh4','transfer8','same_deph8','same_row8','spectral']])
if __name__=='__main__':
    file=Path('alt_wide.json');st=time.time()
    if '--read' in sys.argv:show(json.loads(file.read_text()))
    else:
        rows=[]
        with ProcessPoolExecutor(int(os.environ.get('ALT_WORKERS','11'))) as pool:
            for j,r in enumerate(pool.map(evaluate,subset())):
                rows.append(r)
                if (j+1)%5==0:print(j+1,round(time.time()-st,3),flush=True)
        if '--save' in sys.argv:file.write_text(json.dumps(rows))
        else:
            ref=json.loads(file.read_text())
            for a,b in zip(rows,ref,strict=True):assert a['seed']==b['seed'] and max(abs(b['res'][k]-v) for k,v in a['res'].items())<1e-8
        show(rows)
