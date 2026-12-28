from stress import *
def run(count=128):
    out={'check':check(),'cases':[]}
    for K in (4,8,12,16):
        for gain in (.25,1.):
            caps=[m for m in (4,8,16,32) if m<1<<(K//2)]
            rows=[]
            start=perf_counter()
            for j in range(count):
                line=[]
                for p in (.2,.8):
                    traj=tape(K,288333+1000*K+j,p)
                    v=vector(K,gain,traj);z=measurements(scores(v,K))
                    record=dict(exact=z.real.tolist(),orthogonal=z.imag.tolist(),ent=ent(v,K))
                    for cap in caps:
                        a=measurements(truncated(K,gain,traj,cap))
                        record[str(cap)]=a.real.tolist()
                    line.append(record)
                rows.append(line)
            out['cases'].append(dict(K=K,gain=gain,caps=caps,rows=rows))
            Path('records.json').write_text(json.dumps(out,separators=(',',':')))
            print('K',K,'coupling scale',gain,'time',perf_counter()-start,flush=True)
if __name__=='__main__':run()
