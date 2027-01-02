"""Schedule classical timing without looking at truth or calculating loss."""
import os,subprocess,time,json,sys,platform
from pathlib import Path
from time import perf_counter as timer
import numpy as np
import timedfit,classic
from freezer import save,check,sha,utc
assert not Path('ideal.json').exists()
os.umask(0o077)
assert os.environ.get('OPENBLAS_NUM_THREADS')=='1'
names=['empirical','bic','bayes']
data={'commitment':check(),'utc':utc(),'python':sys.version,'numpy':np.__version__,'platform':platform.platform(),'first':{},'repeats':{}}
for name in names:
    tic=timer()
    b=subprocess.check_output([sys.executable,'timedfit.py',name])
    elapsed=timer()-tic
    r=json.loads(b)
    r['first_process_s']=elapsed
    data['first'][name]=r;data['repeats'][name]=[]
    print('first full process',name,round(elapsed,5),flush=True)
assert len({r['sha256'] for r in data['first'].values()})==1
for i in range(11):
    for name in names[i%3:]+names[:i%3]:
        r=timedfit.once(name)
        for k in ['sha256','counts','p']:assert r.pop(k)==data['first'][name][k]
        data['repeats'][name].append(r)
data['median']={n:{k:float(np.median([r[k] for r in rows])) for k in rows[0]} for n,rows in data['repeats'].items()}
save('ideal.json',data)
print('frozen estimates',sha('ideal.json'))
print(data['median'])
