from ip_jobs import *
def read(name):return json.loads(Path('ip_'+name+'.json').read_text())
def ordinary():
    db=read('fine');rows=db['rows']
    assert db['policy']==read('fine_cal')['policy'] and db['grid']==read('fine_cal')['grid']
    assert len(rows)==288 and len(read('compact'))==384
    assert len(set(r['seed'] for r in rows+read('compact')))==432
    assert {r['seed'] for r in rows}=={r['seed'] for r in records(False,True)}
    assert {r['seed'] for r in read('compact')}=={r['seed'] for r in records(False,False)}
    return [r for r in rows if not r['case'].startswith('sign')]
if __name__=='__main__':
    w=ordinary();check_seeds()
    for key in ['res','pure','small']:
        print(key,[(k,round(float(np.mean([r[key][k] for r in w])),8)) for k in w[0][key]])
    for tag in ['total',*sorted(set(r['case'] for r in w))]:
        a=[r for r in w if tag=='total' or r['case']==tag]
        for k in ['single','matched','cut','deph','cross','walk','local','spectral']:
            print(tag,k,interval(a,'multi',k),interval(a,'multi',k,True),sum(r['res']['multi']<r['res'][k] for r in a),len(a))
    print('Exact small-grid analysis')
    for sig in [False,True]:
        w=[r for r in read('compact') if r['case'].startswith('sign')==sig]
        for k in ['single','cut','deph','cross','walk','local','matched','mid','spectral']:
            print(sig,k,interval(w,'multi',k),interval(w,'multi',k,True))
