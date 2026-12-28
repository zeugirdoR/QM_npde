"""Known bypass plus all accepted active shots, compared with direct multinomial readout."""
from mh_test import *
methods=('net','pinch','pop','pilot_net','pilot_pinch','pilot_pop')
def generate():
    cases=[]
    for fine in [False,True]:
        rows=[r for r in json.loads(Path('mh_'+('fine' if fine else 'main')+'.json').read_text()) if
              r['part']=='main' and not r['case'].startswith('sign') and (not fine or r['d']*r['b']==12)]
        groups=defaultdict(list)
        for r in rows:groups[(Grid(r['d'],r['b']),r['n'])].append(r)
        for (g,n),group in groups.items():
            ps=[];hs=[];ws=[]
            for r in group:
                _,X,W=ds.data(r);ps.append(g.counts(X)/n);hs.append(model.pilot(g,X)[1]);ws.append(W.mean(0))
                d={k:r[k] for k in ['seed','case','n','part','fine']};d['res']={k:r['res'][k] for k in ['pilot','spectral','local','off']}
                cases.append(d)
            W=np.stack(ws)
            for j,k in enumerate(methods):
                P=np.stack(hs if k.startswith('pilot_') else ps)
                a,t,l=policy(n)[k]
                Q=apply(P,g,k.removeprefix('pilot_'),(a,t,1.))
                for r,row,p,q,w in zip(group,cases[-len(group):],P,Q,W,strict=True):
                    rng=np.random.default_rng(r['seed']+840397129+7919*j)
                    assert np.min(q)>-1e-10 and abs(q.sum()-1)<1e-10
                    q=q.clip(min=0);q/=q.sum()
                    exact=score(p+l*(q-p),w)
                    assert abs(exact-r['res'][k])<1e-10
                    row['res'][k]=float(exact)
                    for s in SHOTS:
                        samples=rng.multinomial(s,q,size=5)/s
                        row['res'][k+str(s)]=float(score((1-l)*p+l*samples,w).mean())
            print(g,n,len(cases),flush=True)
    return cases
def show(rows):
    for fine in [False,True]:
        w=[r for r in rows if r['fine']==fine]
        print('fine 4096' if fine else 'compact',len(w),'pilot, spectral, local',*[avg(w,k) for k in ['pilot','spectral','local']])
        for n in (*SHOTS,''):
            print('active',n or 'ideal',*methods,*[round(avg(w,k+str(n)),8) for k in methods])
            for a,b in [('net','pinch'),('net','pop'),('pilot_net','pilot_pinch'),('pilot_net','pilot_pop'),('pilot_net','pilot'),('pilot_net','spectral')]:
                print(a,b,interval(w,a+str(n),b+(str(n) if b in methods else '')))
if __name__=='__main__':
    f=Path('mh_shots.json')
    if '--read' in sys.argv:show(json.loads(f.read_text()));sys.exit()
    rows=generate();show(rows)
    if '--save' in sys.argv:f.write_text(json.dumps(rows,separators=(',',':')))
    else:
        for r,s in zip(rows,json.loads(f.read_text()),strict=True):
            assert r['seed']==s['seed'] and max(abs(s['res'][k]-v) for k,v in r['res'].items())<2e-9
