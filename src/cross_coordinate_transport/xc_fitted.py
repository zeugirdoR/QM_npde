"""Apply the frozen circuit settings to fixed small pools of initially independent input pairs."""
from xc_pooled import *
def configs():
    policy=json.loads((base/'xc_policy.json').read_text())
    for j,(name,m,b) in enumerate([('joint',6,1),('chain',8,2)]):
        for label in ['ideal','small']:
            for n in ['256','4096','65536']:
                specs=policy[label][n]
                for k in (['deep','shallow'] if label=='ideal' else ['net']):
                    d,w=specs[k];L=d['depth'] or 2*m
                    phase=math.pi if d['mode']=='cz' else math.pi/2
                    ranktag=label+'_'+n+'_'+k+('_net' if specs[k]==specs['net'] and k!='net' else '')
                    yield ranktag,(name,m,b,9814252071+j,32,d['a'],d['k'],d['u'],L,phase,w)
def printrow(row):
    print(row['setting'],end=' ');display(row)
def run_all():
    f=Path(__file__).with_suffix('.json')
    if '--read' in sys.argv:
        for row in json.loads(f.read_text()):printrow(row)
        return
    rows=[];config=list(configs())
    with ProcessPoolExecutor(3) as pool:
        for (label,args),row in zip(config,pool.map(experiment,[c for label,c in config]),strict=True):
            row['setting']=label;rows.append(row);printrow(row)
    if '--save' in sys.argv:f.write_text(json.dumps(rows,indent=1))
    else:
        for r,s in zip(rows,json.loads(f.read_text()),strict=True):
            assert r['setting']==s['setting'] and list(r['setup'])==s['setup']
            for k in r['result']:
                for what in ['mean','maximum','pooled','mixed']:
                    assert abs(r['result'][k][what]-s['result'][k][what])<2e-6,(r['setting'],k,what)
if __name__=='__main__':run_all()
