from summaries import *
def run():
    K=16
    results=[]
    for design in range(1,9):
        os.environ['DROPLET_CONTROL_OFFSET']=str(173*design)
        plan.cache_clear();dense_plan.cache_clear()
        for g in (.25,1.):
            rows=[];cap=8 if g<1 else 16
            for n in range(32):
                pair=[]
                for p in (.2,.8):
                    tr=tape(K,188811+1000*design+n,p)
                    v=vector(K,g,tr)
                    z=measurements(scores(v,K)).real
                    m=measurements(truncated(K,g,tr,cap)).real
                    pair.append(np.stack([z,m]).tolist())
                rows.append(pair)
            last=[suffix(K,g,p,6) for p in (.2,.8)]
            results.append(dict(design=design,gain=g,passive_tail=last,cap=cap,rows=rows))
            print('finished',design,g,flush=True)
            Path('holdout.json').write_text(json.dumps(results,separators=(',',':')))
    os.environ.pop('DROPLET_CONTROL_OFFSET',None)
    plan.cache_clear();dense_plan.cache_clear()
def report():
    res=json.loads(Path('holdout.json').read_text())
    for g in (.25,1.):
        sub=[r for r in res if r['gain']==g]
        x=np.array([i['rows'] for i in sub])
        # Independent design-specific contrasts. Remove MC variance to estimate mean squared contrast.
        a=x[:,:,:,0,:];m=x[:,:,:,1,:]
        y=a[:,:,1]-a[:,:,0]
        d=y.mean(axis=1);v=y.var(axis=1,ddof=1)/y.shape[1]
        mse=(d**2-v).mean(0)
        err=np.sqrt(((a-m)**2).mean((0,1,2)))
        ctl=np.sqrt((a**2).mean((0,1,2)))
        edge=np.diff(np.array([i['passive_tail'] for i in sub]),axis=1).ravel()
        print('coupling',g,'designs',len(sub),'cap',sub[0]['cap'],'order center right mean')
        print('RMS individual signal',ctl)
        print('RMS MPS error',err)
        print('Mean contrast squared, corrected for MC',mse)
        print('Standard error across designs', (d**2-v).std(axis=0,ddof=1)/sqrt(len(sub)))
        print('MC-corrected MSE right contrast minus six-step surrogate',np.mean((d[:,1]-edge)**2-v[:,1]))
        print('Right contrast Pearson correlation with six-step surrogate',np.corrcoef(d[:,1],edge)[0,1])
if __name__=='__main__':
    run();report()
