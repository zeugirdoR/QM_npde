"""Pooled analysis. Negative paired differences favor the first estimator."""
import mh_test as mt,numpy as np,json
from pathlib import Path
def show(rows):
    for stress in (False,True):
        w=[r for r in rows if r['case'].startswith('sign')==stress]
        print('stress' if stress else 'ordinary',len(w),'paired H vs net or corresponding family, H between predictions if applicable')
        for k in w[0]['res']:
            if k[-1].isnumeric():continue
            ref='pilot_net' if k.startswith('pilot_') else 'full_net' if k.startswith('full_') else 'strong_net' if k.startswith('strong_') else 'deep' if k=='deep_pinch' else 'net'
            sep=np.mean([r['sep'][k] for r in w]) if k in w[0]['sep'] else -1.
            print(k,'%.9f'%mt.avg(w,k),mt.interval(w,ref,k),('%.8f'%sep if sep>=0 else ''))
        for a,b in [('pilot_net','pilot'),('pilot_net','spectral'),('pilot_net','net'),('strong_net','off'),('deep','off'),('full_net','off')]:
            print('effect',a,b,mt.interval(w,a,b))
        for n in [4096,65536]:
            u=[r for r in w if r['n']==n]
            print('size',n,'off net second matched_second pinch pop local free pilot spectral strong_net deep',*[round(mt.avg(u,k),8) for k in ['off','net','second','matched_second','pinch','pop','local','free','pilot','spectral','strong_net','deep']])
            for k in ['off','matched_second','matched_product','matched_local','second','matched_pinch','local']:
                print('detail',n,k,'%.8g'%np.mean([r['sep'][k] for r in u]),mt.interval(u,'net',k))
        for k in ['off','pinch','pop','local','pilot']:
            print('ignorance',k,mt.interval(w,'net',k,True))
if __name__=='__main__':
    for tag in ('main','fine'):
        p=Path('mh_'+tag+'.json')
        if p.exists():
            print(tag);show(json.loads(p.read_text()))
