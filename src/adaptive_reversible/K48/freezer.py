import hashlib,json,secrets,os
from pathlib import Path
from datetime import datetime,timezone
import numpy as np
import adaptive_magnifier as a
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def utc():return datetime.now(timezone.utc).isoformat()
def save(path,data):
 p=Path(path); tmp=p.with_suffix('.tmp')
 tmp.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')
 tmp.replace(p)
def check():
 f=json.loads(Path('freeze.json').read_text())
 assert all(sha(k)==h for k,h in f['files'].items())
 assert f['source_sha256']==sha('sealed.json')
 return sha('freeze.json')
def bind():
 check()
 return [a.SourceSpec(a.parse_edge_name(x['edge']),tuple(x['alpha']),x['theta'],x['sign']) for x in json.loads(Path('sealed.json').read_text())['sources']]
if __name__=='__main__':
 os.umask(0o077)
 assert not any(Path(q).exists() for q in ('freeze.json','sealed.json','run.json'))
 S=a.draw_sealed_sources(np.random.default_rng(secrets.randbits(128)),16,16,16)
 save('sealed.json',{'salt':secrets.token_hex(32),'sources':[dict(edge=a.edge_name(s.edge),alpha=list(s.alpha),theta=s.theta,sign=s.sign) for s in S]})
 names=['protocol.md','fit.py','classic.py','adaptive_magnifier.py','layout.py','freezer.py']
 save('freeze.json',{'utc':utc(),'source_sha256':sha('sealed.json'),'files':{k:sha(k) for k in names}})
 print('blind K48 commitment',check())
