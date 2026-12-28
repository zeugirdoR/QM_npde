"""Check shared inputs, population comparisons, order witness and readout identities."""
import json,numpy as np,bench
from pathlib import Path
import overlap,dynamics
s,g,w,c=(json.load(open(k+'.json')) for k in ['signed','grid','wide','calibration'])
assert [len(t) for t in [s,g,w,c]]==[168,240,72,144]
assert len({r['seed'] for r in s+g+c})==552
idmap={r['seed']:r for r in g}
assert len({r['seed'] for r in w})==72
for r in w:
    x=idmap[r['seed']]
    assert x['grid']==r['grid'] and all(x['res'][k]==r['res'][k] for k in ('AB','base'))
print('552 distinct data seeds. Common controls and AB match on 72 paired inputs.')
for label,rows,k in [('wide',w,'wide'),('AB',w,'AB'),('AB',g,'AB'),('calibrated',c,'calibrated')]:
    for cp in ['grid','base','matched_budget'] if k=='calibrated' else ['grid','base']:
        x=np.array([r['res'][k][1]-(r['grid'] if cp=='grid' else r['res'][cp][1]) for r in rows])
        print(label,len(rows),cp,bench.interval(x),'wins',sum(x<0),'ties',sum(x==0))
t=json.load(open('grid_time.json'))
assert len(t)==24
for mode in ['AB','wide']:
    tt=[r for r in t if r['mode']==mode]
    assert len({r['seed'] for r in tt})==12 and len({(r['case'],r['n']) for r in tt})==12
    for r in tt:
        assert any(y['seed']==r['seed'] and y['case']==r['case'] and y['n']==r['n'] for y in w)
        assert sum(k['shots'] for k in r['jobs'])==r['shots']
        assert sum(sum(k['counts'].values())*k['shots'] for k in r['jobs'])==r['gates']
        assert all(len(x)==5 for x in r['times'])
p,q=[np.array(r['jobs'][0]['prob']) for r in json.load(open('demo/records.json'))[:2]]
assert abs(p[[2,8]].sum()-np.sin(np.pi/8)**2/4)<1e-12 and q[[2,8]].sum()<1e-14
assert abs(q[[4,14]].sum()-np.sin(np.pi/8)**2/4)<1e-12 and p[[4,14]].sum()<1e-14
print('Order probabilities',p[[2,8]].sum(),q[[2,8]].sum())
rng=np.random.default_rng(170322)
for m in range(3,10):
    D=1<<m;K=D//2;v=np.zeros(D,complex);v[[0,K]]=1/np.sqrt(2)
    M=overlap.direct(v,overlap.sequence('wide',m))
    assert max(abs(M@v.conj()-(.5+M[0,K])*v))<1e-12
    for mode in ('AB','wide','wide_rev','repeat'):
        z=rng.normal(size=D)+1j*rng.normal(size=D);S=np.vdot(z,z).real
        q,u=overlap.run(z/np.sqrt(S),mode);y=u*np.sqrt(S)
        C=rng.choice(D,size=3,replace=False);a=len(C);R=777
        var=0;mu=np.zeros(a,complex)
        for i in range(2):
            p=dynamics.phase_law(q,y,S,C,i*np.pi/2)[:,C]
            delta=p[0]-p[1];mu+=1j**i*np.sqrt(a*S)*delta
            var+=np.sum(p.sum(axis=0)-delta**2)*a*S/R
        expected=(a*S*(1+q[C].sum())-np.vdot(y[C],y[C]).real)/R
        assert abs(var-expected)<1.e-11 and max(abs(mu-y[C]))<1.e-11
print('Passed the rank-example readout identity, unconditional mean and summed variance checks.')
