"""Paired summaries for the combined cohorts, main readout and direct slope."""
from dg_test import *
def summarize(db):
    for a in [.8,.2]:
        for n in [256,4096]:
            all0=[r for r in db if r.get('a')==a and r['n']==n]
            print('pooled',a,n,'hits',sum(r['hit'] for r in all0),'of',len(all0))
            print(*[k+'=%.8f'%avg(all0,k) for k in ['chain','degree3','degree5','refit','pilot','with_pilot','any','v98','partial','uniform','known']])
            print('paired',interval(all0),'vs refit',interval(all0,h='refit'))
            for d in [6,9,12,15]:
                u=[r for r in all0 if r['d']==d]
                v=[r for r in u if r['part']=='main']
                print('d',d,'r',order(d),'hits',sum(r['hit'] for r in u),'H chain deg3 refit 98% partial',*['%.7f'%avg(u,k) for k in ['chain','degree3','refit','v98','partial']],'slope %.8f'%np.mean([r['coef'] for r in u]),'paired',interval(u))
                print('main shots',*[k+'=%.6f'%avg(v,k) for k in ('chain','compact64','compact1024','hist1024','compact16384','hist16384')])
    for group in ['ordinary','stress']:
        u=[r for r in db if 'a' not in r and r['case'].startswith('sign')==(group=='stress')]
        print(group,len(u))
        for k in ['chain','dephased','pilot','direct','trunc3','degree3','degree5','any','refit','spectral']:
            print(k,avg(u,k),interval(u,h=k))
        for k in ['chain','compact64','compact1024','hist1024','compact16384','hist16384']:print('main',k,avg([r for r in u if r['part']=='main'],k))
    print('largest H difference to XOR',max(abs(r['res']['chain']-r['res']['direct']) for r in db))
if __name__=='__main__':summarize(json.loads(Path('dg_results.json').read_text()))
