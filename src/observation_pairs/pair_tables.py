"""Report compact/fine, cohort, family and finite-shot comparisons."""
from pair_test import *
def read(stem):return json.loads(Path(stem+'.json').read_text())
def summarize_all():
    main=read('pair_main');fine=read('pair_fine');budget=read('pair_budget')
    assert len(main)==768 and len(fine)==576 and len(set(r['seed'] for r in main+fine))==864
    for tag,rset in [('compact',main),('fine',fine)]:
        rows=[r for r in rset if not r['case'].startswith('sign')]
        suffix='' if tag=='compact' else '_65536'
        for part in ['main','repeat']:
            u=[r for r in rows if r['part']==part]
            print(tag,part,len(u),{k:round(avg(u,k+suffix),8) for k in ['echo','cs','deph','cross']})
        for case in sorted({r['case'] for r in rows}):
            u=[r for r in rows if r['case']==case]
            print(tag,case,'echo minus cross',interval(u,'echo'+suffix,'cross'+suffix),'minus deph',interval(u,'echo'+suffix,'deph'+suffix))
        for n in ds.SIZES:
            u=[r for r in rows if r['n']==n]
            print(tag,n,'echo minus cross',interval(u,'echo'+suffix,'cross'+suffix),'minus deph',interval(u,'echo'+suffix,'deph'+suffix))
        u=[r for r in budget if r['fine']==(tag=='fine')]
        for k in ['deph','cross','mid']:
            print(tag, '1024',k, interval(u,'old_echo','old_'+k),interval(u,'budget_echo','budget_'+k))
    for k in ['mid','deph','cross','matched_deph','sym']:
        w=[r for r in main if not r['case'].startswith('sign')]
        print('integration standard error',k,np.std(np.mean([r['quad'][k] for r in w],0),ddof=1)/np.sqrt(8))
if __name__=='__main__':summarize_all()
