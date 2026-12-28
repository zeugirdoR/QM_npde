"""Additional paired comparisons and checks on the nonoverlapping holdouts."""
from xc_test import *
def read(stem):return json.loads(Path(stem+'.json').read_text())
def tables():
    main=read('xc_main');fine=read('xc_fine');follow=read('xc_refit')['rows'];eight=read('xc_eight')
    assert len(set(r['seed'] for r in main+fine+follow+eight))==1104
    assert len(eight)==96 and set(r['seed'] for r in eight)<=set(r['seed'] for r in main)
    for tag,records,k,bases in [('compact',main,'net',['mid','deph','walk','cross','local','matched_vertical']),('large',fine,'shallow_65536',['shallow_deph_65536','cross_65536','walk_65536','matched_deph_65536']),('follow',follow,'echo',['deph','cross','walk','matched','vertical','spectral'])]:
        u=[r for r in records if not r['case'].startswith('sign')]
        for part in sorted(set(r['part'] for r in u)):
            rs=[r for r in u if r['part']==part]
            print(tag,part,len(rs),{j:round(avg(rs,j),8) for j in [k]+bases})
        for case in sorted(set(r['case'] for r in u)):
            rs=[r for r in u if r['case']==case]
            print(tag,case,{j:round(interval(rs,k,j)[0],8) for j in bases})
        for b in bases:print(tag,k,b,interval(u,k,b),interval(u,k,b,True))
if __name__=='__main__':tables()
