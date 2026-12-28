from alt_study import *
def read(k):
    return json.loads(Path('alt_'+k+'.json').read_text())
def rows(sig=False):
    db=read('study');rules=read('study_cal')
    assert db['policy']==rules['policy'] and db['grid']==rules['grid']
    assert [r['seed'] for r in db['rows']]==[r['seed'] for r in records(False)]
    return [r for r in db['rows'] if r['case'].startswith('sign')==sig]
def summary():
    unique()
    for sig in (False,True):
        w=rows(sig)
        print('signed' if sig else 'ordinary',len(w))
        for k in w[0]['res']:
            print(k,round(avg(w,k),8),*[round(avg([r for r in w if r['n']==n],k),7) for n in ds.SIZES])
        for a in ['coh4','coh_best','active_coh4','strong_pi','coh2']:
            for b in w[0]['res']:
                print('paired',a,b,interval(w,a,b),interval(w,a,b,True),sum(r['res'][a]<r['res'][b] for r in w))
        for n in ds.SIZES:
            sub=[r for r in w if r['n']==n]
            for b in ['same_cut4','same_deph4','same_none4','deph4','row4','spectral','pilot','perm']:
                print('sample',n,b,interval(sub,'coh4',b))
        for tag in sorted({r['case'] for r in w}):
            sub=[r for r in w if r['case']==tag]
            for k in ['coh4','same_cut4','deph4','row4','perm','pilot','spectral']:
                print('family',tag,k,round(avg(sub,k),7),interval(sub,'coh4',k))
if __name__=='__main__':summary()
