"""Same-grid means and intervals quoted in the research note."""
from mh_test import *
def report_tables():
    data=json.loads(Path('mh_fine.json').read_text())
    ordinary=[r for r in data if not r['case'].startswith('sign') and r['d']*r['b']==12]
    assert len(ordinary)==480
    for k in ['off','net','pinch','pop','free','smooth','local','pilot','spectral','full_net','full_pop','deep','strong_net','matched_second','matched_product','pilot_net','pilot_pinch','pilot_pop']:
        ref='pilot_net' if k.startswith('pilot_') else 'full_net' if k.startswith('full_') else 'net'
        print(k,avg(ordinary,k),ref,'minus',k,interval(ordinary,ref,k))
    for case in sorted({r['case'] for r in ordinary}):
        u=[r for r in ordinary if r['case']==case]
        print(case,interval(u,'net','local'),interval(u,'net','pop'))
    for n in ds.SIZES:
        u=[r for r in ordinary if r['n']==n]
        print(n,{k:avg(u,k) for k in ['net','off','strong_net','deep','local','pilot']})
    main=[r for r in ordinary if r['part']=='main']
    for n in SHOTS:
        print(n,{k:avg(main,k+str(n)) for k in ['net','pinch','pop','pilot_net']})
    print('pilot_plus vs spectral',interval(ordinary,'pilot_net','spectral'))
    print('paired mean H, quadratic vs exact',np.mean([r['sep']['matched_second'] for r in ordinary]))
    print('seed overlap across resolutions checked below')
    small=json.loads(Path('mh_main.json').read_text())
    assert set(x['seed'] for x in small)<=set(x['seed'] for x in data)
    for tag,rs in [('compact',small),('fine',data)]:
        for p in ['main','repeat']:
            u=[r for r in rs if r['part']==p and not r['case'].startswith('sign')]
            print(tag,p,{k:avg(u,k) for k in ['net','local','pilot','pinch','pop','spectral']})
        for p in (False,True):
            u=[r for r in rs if r['case'].startswith('sign')==p]
            for k in ['local','pilot','pinch','pop','matched_second']:
                print(tag,'sign' if p else 'ordinary',k,interval(u,'net',k))
if __name__=='__main__':report_tables()
