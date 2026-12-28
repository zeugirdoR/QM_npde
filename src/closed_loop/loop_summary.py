from loop_study import *
def read(key):
    return json.loads(Path('loop_'+key+'.json').read_text())
def rows(signed=False):
    db=read('test')
    assert [r['seed'] for r in db]==[r['seed'] for r in records(False)]
    return [r for r in db if r['case'].startswith('sign')==signed]
def summary():
    unique()
    for n in ds.SIZES:
        for key in ['coh2','coh4','coh_best','cut4','mid4','deph4','swap4','shuffle8','L3_g4']:
            print(n,key,*fitted(n,key))
    for sig in (False,True):
        w=rows(sig)
        print('signed' if sig else 'ordinary',len(w),max(r['max_marginal_error'] for r in w))
        for k in w[0]['res']:
            print(k,round(avg(w,k),8),*[round(avg([r for r in w if r['n']==n],k),7) for n in ds.SIZES])
        for a in (['coh2'] if sig else ['coh4','coh_best','coh2','L3_g4','active_coh4']):
            for b in w[0]['res']:
                print('paired',a,b,interval(w,a,b),interval(w,a,b,True),sum(r['res'][a]<r['res'][b] for r in w))
        for n in ds.SIZES:
            sub=[r for r in w if r['n']==n]
            for b in ['deph2','same_cut2','deph4','same_cut4','mid4','cut4','swap4','balanced_pilot','spectral','pilot']:
                if b in w[0]['res']:print('sample',n,b,interval(sub,'coh2' if sig else 'coh4',b))
        for tag in sorted({r['case'] for r in w}):
            sub=[r for r in w if r['case']==tag]
            for k in ['coh2','deph2','coh4','same_cut4','deph4','cut4','mid4','swap4','pilot','spectral','balanced_pilot','balanced_spectral']:
                if k in w[0]['res']:print('family',tag,k,round(avg(sub,k),7),interval(sub,'coh2' if sig else 'coh4',k))
if __name__=='__main__':summary()
