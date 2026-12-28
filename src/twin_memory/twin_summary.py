from twin_study import *
def read(tag):return json.loads(Path('twin_'+tag+'.json').read_text())
def rows(sig=False):
    db=read('test')
    assert [a['seed'] for a in db]==[r['seed'] for r in records(False)]
    return [r for r in db if r['case'].startswith('sign')==sig]
def summary():
    unique()
    for sig in (False,True):
        w=rows(sig)
        print('signed' if sig else 'ordinary',len(w))
        for k in w[0]['res']:print(k,round(avg(w,k),8),*[round(avg([r for r in w if r['n']==n],k),7) for n in ds.SIZES])
        for a in ['coh','blend_coh','exact_coh','contrast','long','wide8']:
            for b in w[0]['res']:
                print('paired',a,b,interval(w,a,b),interval(w,a,b,True),sum(r['res'][a]<r['res'][b] for r in w))
        for n in ds.SIZES:
            sub=[r for r in w if r['n']==n]
            for b in ['deph','cut','bridge','same_deph','local','no_mix','spectral','pilot']:
                print('sample',n,b,interval(sub,'coh',b))
        for tag in sorted({r['case'] for r in w}):
            sub=[r for r in w if r['case']==tag]
            for k in ['coh','blend_coh','deph','same_deph','cut','bridge','local','pilot','spectral']:
                print('family',tag,k,round(avg(sub,k),7),interval(sub,'coh',k))
if __name__=='__main__':summary()
