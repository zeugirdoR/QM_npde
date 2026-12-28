"""Recalculate headline comparisons from the saved, paired records."""
import json
from pathlib import Path
import numpy as np
from analysis import read, vec, parts, ci

def load(name):
    return json.loads(Path(name).read_text())

def main():
    trials=read()
    main_rows=[z for z in trials if z['cohort']=='main']
    stress=[z for z in trials if z['cohort']=='stress']
    assert len(main_rows)==256 and len(stress)==64
    assert len(parts(main_rows))==8 and all(len(row[2])==32 for row in parts(main_rows))
    assert all(x['jobs']==18 and x['shots']==18*65536 for x in trials)
    for name in ['raw','blind','flag','tag','sampled','prior','fast','direct','gaussian','walsh']:
        v=vec(main_rows,name)
        assert np.all((v>=0)&(v<=1))
        ms=np.median(vec(main_rows,name,'ms')) if 'ms' in main_rows[0]['scores'][name] else None
        print(name,'mean H',round(v.mean(),8),'median CPU ms',None if ms is None else round(ms,5))
    for k in ['tag','sampled']:
        wins=vec(main_rows,k)<vec(main_rows,'fast')
        faster=vec(main_rows,k,'ms')<vec(main_rows,'fast','ms')
        print(k,'versus fast, paired difference and 95% CI',ci(main_rows,k,'fast'))
        print('Lower H, faster, joint',wins.sum(),faster.sum(),(wins&faster).sum())
    for k in ['blind','flag','raw']:
        print('Lower H with full detector than',k,int(sum(vec(main_rows,'tag')<vec(main_rows,k))))
    print('Median expected references',np.median([x['expected_pilot_copies'] for x in main_rows]))
    logs=load('host.json')
    bonds=load('bonds.json')
    ids={x['seed'] for x in trials}
    assert len(logs)==len(bonds)==len(ids) and ids=={x['seed'] for x in logs}=={x['seed'] for x in bonds}
    am={x['seed'] for x in main_rows}
    print('Largest main-sample lower bound on Schmidt components for 99% weight',
          max(x['lower'] for x in bonds if x['seed'] in am))
    for k in ('host','fast'):
        print('Separate timing pass, median ms',k,np.median([np.median(x['clocks'][k]) for x in logs if x['seed'] in am]))
    print('Stress mean H, full and compact baseline',*[vec(stress,k).mean() for k in ['tag','fast']])
    record=load('example_record.json')
    assert len(record)==18 and all(sum(h['counts'])==4096 for h in record)
    print('All record consistency checks passed.')
if __name__=='__main__':main()
