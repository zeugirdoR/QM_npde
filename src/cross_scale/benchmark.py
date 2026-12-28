"""Continuous Hellinger comparisons. Old records are used only for seed matching and audit."""
from pathlib import Path
import numpy as np,time,sys,json
from scipy.stats import t
import model as m,truth
from roots import Grid
RATIOS=[16,128,1024,8192]
def interval(rows,key,base):
    groups={}
    for r in rows:groups.setdefault((r['case'],r['n']),[]).append(r['res'][key]-r['res'][base])
    x=np.array(list(groups.values()));u=x.var(axis=1,ddof=1)/x.shape[1]
    if not np.any(u):return np.repeat(x.mean(),3)
    se=np.sqrt(u.sum())/len(u);df=u.sum()**2/np.sum(u*u/(x.shape[1]-1));h=t.ppf(.975,df)*se
    return np.array([x.mean(),x.mean()-h,x.mean()+h])
def run(g,X,W,name,N,seed,old=None,shots=True):
    H=lambda q:truth.assess(q,W)['H']
    res={};p,q,h=m.pilot(g,X);s=np.sqrt(p);P,norm=m.planes(g,s,h)
    A=m.laws(g,s,P);B=m.laws(g,np.sqrt(q),P)
    ca=m.laws(g,s,P,True);cb=m.laws(g,np.sqrt(q),P,True)
    k=m.optimum(m.val(A,h));l=m.optimum(m.val(ca,h))
    # Also test the learner on unfiltered starts, with the same validation data.
    pil,j0=m.fit(g,X,base='selector')
    half,j1=m.fit(g,X,base='half')
    sel=m.pilot(g,X,base='selector')[1];hp=m.pilot(g,X,base='half')[1]
    res=dict(half=H(hp),half_cross=H(half),selector=H(sel),selector_cross=H(pil),root=H(q),
             cross=H(B[k]),matched_classical=H(cb[l]),fixed_quarter=H(B[3]),reverse=H(m.Engine(g,np.sqrt(q)).evaluate(m.rotation(P,-m.STEPS[k]))))
    if old is not None:
        d=old['res']
        assert abs(res['root']-d.get('root',d.get('root_fft')))<1.e-9
        assert abs(res['selector']-d['selector'])<1.e-9
        res['previous_AB']=d.get('scaled',d.get('scaled_AB'))
    # All validation choices precede truth scoring. No measurement is discarded.
    ch={};jobs={}
    if shots:
        for ratio in RATIOS:
            L=ratio*g.M;rng=np.random.default_rng(seed+ratio*37+3465121)
            eq=[];hardware=[];allshots=[];forced=[];picks=[]
            for rep in range(6):
                def sample(y):return rng.multinomial(L,y)/L
                a=np.stack([A[0]]+[sample(u) for u in A[1:]]) if P else A
                score=m.val(a,h);j=m.optimum(score);picks.append(j)
                eq.append(H(B[j]));hardware.append(H(sample(B[j])) if j else res['root'])
                # A separate full sampling comparison scores the unmodified pilot from shots too.
                score[0]=m.val(sample(A[0]),h)
                y=m.optimum(score);allshots.append(H(sample(B[y])))
                forced.append(H(sample(B[k])))
            key=str(ratio);ch[key]=picks;jobs[key]=L*((len(A)-1)*int(bool(P))+np.mean(np.array(picks)>0))
            for label,arr in [('choice',eq),('hybrid',hardware),('sampled',allshots),('fixedchoice',forced)]:
                res[label+key]=float(np.mean(arr))
    z=abs(m.fwd(g,np.sqrt(q)))**2;delta=m.change(z,m.rotation(P,m.STEPS[k]))
    return dict(case=name,n=N,seed=seed,j=k,control=l,selector_step=j0,half_step=j1,planes=len(P),
            gain=norm,mu=float(z[1:]@z[1:]),rank=int(np.sum(abs(delta)>1.e-13)),
            movement=float(np.linalg.norm(np.sqrt(B[k])-np.sqrt(q))/np.sqrt(2)),chosen=ch,jobs=jobs,res=res)
def summary(rows):
    print(len(rows),'paired datasets. H, paired difference from root with 95% interval, wins ties losses.')
    for lab in rows[0]['res']:
        y=np.array([r['res'][lab] for r in rows]);d=y-[r['res']['root'] for r in rows]
        print(lab,'%.9f'%y.mean(),interval(rows,lab,'root').round(9),sum(d< -1.e-12),sum(abs(d)<=1.e-12),sum(d>1.e-12))
    for x,y in [('cross','matched_classical'),('half_cross','half'),('selector_cross','selector'),('cross','reverse')]:
        print(x,'minus',y,interval(rows,x,y))
    print('ideal step frequencies',np.bincount([r['j'] for r in rows],minlength=6))
    for k in rows[0]['chosen']:
        print(k,'hybrid active',sum(i>0 for r in rows for i in r['chosen'][k]),'of',6*len(rows),'mean total shots',round(np.mean([r['jobs'][k] for r in rows])))
    print('mean nonzero pair mass and average H movement',np.mean([r['mu'] for r in rows]),np.mean([r['movement'] for r in rows]),'max correction rank',max(r['rank'] for r in rows))
    for name in dict.fromkeys(r['case'] for r in rows):
        a=[r for r in rows if r['case']==name];print(name,'mean root / cross / ctrl',np.round([np.mean([r['res'][k] for r in a]) for k in ['root','cross','matched_classical']],8),'Δ',interval(a,'cross','root').round(8),'active',sum(r['j']!=0 for r in a))
def check(rows,path):
    if '--save' in sys.argv:path.write_text(json.dumps(rows,separators=(',',':')))
    else:
        old=json.loads(path.read_text());assert len(old)==len(rows)
        for x,y in zip(rows,old):
            assert all(x[k]==y[k] for k in ('seed','case','n','j','control','chosen'))
            assert max(abs(x['res'][k]-y['res'][k]) for k in x['res'])<1.e-9
if __name__=='__main__':
    idx=int('--replicate' in sys.argv)
    path=Path(['first.json','second.json'][idx])
    if '--read' in sys.argv:summary(json.loads(path.read_text()));sys.exit()
    src=json.load(open('replicate.json'))[0] if idx else json.load(open('ablate.json'))
    rows=[];t0=time.time()
    for name,d,b in truth.CASES:
        g=Grid(d,b);W=truth.continuous_weights(name,g)
        for r in src:
            if r['case']!=name:continue
            n,seed=r['n'],r['seed'];X=truth.data(name,g,n,seed)
            rows.append(run(g,X,W,name,n,seed,r))
        print(name,len(rows),round(time.time()-t0,3),flush=True)
    summary(rows);check(rows,path)
