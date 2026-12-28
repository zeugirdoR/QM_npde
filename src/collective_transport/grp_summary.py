from grp_study import *
def read(tag):
    return json.loads(Path('grp_'+tag+'.json').read_text())
def rows(tag,sig=False):
    db=read(tag);rules=read(tag+'_cal')
    assert db['policy']==rules['policy'] and db['grid']==rules['grid']
    assert [r['seed'] for r in db['rows']]==[r['seed'] for r in records(False)]
    return [r for r in db['rows'] if r['case'].startswith('sign')==sig]
def summary():
    unique()
    for sig in (False,True):
        for tag in ('balanced','iid'):
            w=rows(tag,sig)
            print(tag,'signed' if sig else 'ordinary',len(w))
            for k in ['coh2','coh4','coh8','coh_grow','deph_grow','mid_grow','deph8','mid8','same_mid8','same_deph8','pair','perm','walk','coh_best','deph_best','mid_best','active_coh8','active_deph8','active_mid8','active_pair','active_perm','pilot','spectral','hist']:
                print(k,round(avg(w,k),8),*[round(avg([r for r in w if r['n']==n],k),7) for n in ds.SIZES])
            for a in ['coh8','coh_grow','coh4']:
                for b in ['coh2','mid8','deph8','deph_grow','mid_grow','mid4','deph4','pair','perm','walk','spectral']:
                    print('paired',a,b,interval(w,a,b),interval(w,a,b,True),sum(r['res'][a]<r['res'][b] for r in w))
        for k in ['coh8','coh_grow','deph8','pair','perm','walk']:
            w=[dict(r,res={'a':r['res'][k],'b':q['res'][k]}) for r,q in zip(rows('balanced',sig),rows('iid',sig),strict=True)]
            print('balanced minus iid',k,interval(w,'a','b'))
    w=rows('balanced')
    for tag in sorted({r['case'] for r in w}):
        a=[r for r in w if r['case']==tag]
        for k in ['deph8','pair','perm','spectral']:
            print('family',tag,k,interval(a,'coh8',k))
if __name__=='__main__':summary()
