"""Same controls under shot changes, on a balanced sample of main test inputs."""
from guard_connected import *
def cases():
    seen=defaultdict(int)
    for row in get()+get('repeat'):
        k=row['part'],row['case'],row['n'];seen[k]+=1
        if seen[k]<=4:yield row
def sweep(row):
    g,X,W=ds.data(row);w=W.mean(0);src=source(g,X)
    r=replace(fitted(row['n'],'depth2_coh'),L=2)
    res={'formula':row['res']['formula'],'pilot':row['res']['pilot']};info={}
    for key,rule,deph in [('net',r,False),('matched',r,True),('retuned',replace(fitted(row['n'],'deph'),L=2),True)]:
        x=angles(src,rule)
        _,z=chain(x,rule,512,seed(row)+813021,raw=True,deph=deph)
        for s in [8,64,512]:
            res[key+str(s)]=H(decode(src,rule,shaped(read_chain(z[:s]))),w)
        inv=moments(x.reshape(-1,2),rule.beta,rule.gamma,2)
        if deph:inv[1:]=0.
        res[key+'_ideal']=H(decode(src,rule,shaped(inv)),w)
    for t in [0,1,2,3,4,5]:
        y=moments(angles(src,r).reshape(-1,2),r.beta,r.gamma,t)
        info[str(t)]=np.sqrt((y*y).mean(1)).tolist()
    return dict(row,res=res,signals=info)
def report_sweep(w):
    for j in ['8','64','512','_ideal']:
        print(j,*[mean(w,k+j) for k in ['net','matched','retuned']],mean(w,'formula'),interval(w,'net'+j,'formula'))
    for t in range(6):print('RMS',t,np.mean([q['signals'][str(t)] for q in w],0))
if __name__=='__main__':
    if '--read' in sys.argv:rows=read('shots')
    else:
        with ProcessPoolExecutor(int(os.environ.get('GUARD_WORKERS','11'))) as pool:rows=list(pool.map(sweep,cases()))
        if '--save' in sys.argv:Path('guard_shots.json').write_text(json.dumps(rows))
        else:
            for a,b in zip(rows,read('shots'),strict=True):assert max(abs(x-b['res'][k]) for k,x in a['res'].items())<1.e-10
    report_sweep(rows)
