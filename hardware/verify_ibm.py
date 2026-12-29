"""Read two existing IBM job records and compare all shot words to the original local record."""
import logging, warnings, sys, json
from pathlib import Path
logging.disable(logging.CRITICAL)
warnings.simplefilter('ignore')
from benchmark import np, unpack, save, utc, ROOT
from openplan import connect
def main():
    d=json.loads((ROOT/'actual/hardware.json').read_text())
    conn=connect('droplet-open',backend_name=d['backend'])
    report={'verified_utc':utc(),'backend':conn.backend.name,'jobs':{}}
    for kind in ('ibm_coherent','ibm_dephased'):
        local=d['methods'][kind]
        job=conn.retrieve(local['job_id'])
        info=conn.details(job)
        assert info['status']=='DONE' and info['backend']==d['backend']
        print(kind,info['status'],info['job_id'],info['usage'],flush=True)
        assert info['timestamps']==local['ibm']['timestamps']
        result=job.result()
        words=unpack(result[0].data.c,len(d['inputs']),kind=='ibm_dephased')
        equal=np.array_equal(words,local['words'])
        assert equal and words.size==1600
        print('Exact match for all',words.size,'ordered 7-bit words.',flush=True)
        report['jobs'][kind]=dict(**info,words=int(words.size),identical_ordered_words=equal)
    save(ROOT/'actual/ibm_recheck.json',report)
if __name__=='__main__':
    try:main()
    except Exception as err:
        import traceback
        print(type(err).__name__,[(Path(f.filename).name,f.lineno) for f in traceback.extract_tb(err.__traceback__)[-4:]])
        sys.exit(1)
