"""Fresh row-to-query timings on the 4096-cell tasks, with shared operators cached."""
import mh_time as mt
from mh_time import *
mt.KEYS[:]=['net','pinch','pop','free','smooth','local','off','spectral','pilot','host']
if __name__=='__main__':
    f=Path('mh_fine_time.json')
    if '--read' in sys.argv:report_time(json.loads(f.read_text()));sys.exit()
    seen=defaultdict(int);rows=[]
    for r in json.loads(Path('mh_fine.json').read_text()):
        key=r['case'],r['n']
        if r['part']=='main' and r['d']*r['b']==12 and seen[key]<3:rows.append(r);seen[key]+=1
    data=dict(machine=[platform.platform(),platform.python_version(),np.__version__],rows=measure(rows),setup=[])
    report_time(data)
    if '--save' in sys.argv:f.write_text(json.dumps(data))
