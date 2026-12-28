"""Check the fitted branches on independent pairs and deliberately complementary inputs."""
from pair_typical import *
def policies():
    policy=json.loads((d/'pair_policy.json').read_text())
    for n in ('256','4096','65536'):
        cfg,lam=policy[n]['echo']
        yield 'echo_'+n,cfg,[lam]
    assert all(policy[n]['cs'][0]==policy['256']['cs'][0] for n in policy)
    yield 'cs',policy['256']['cs'][0],[policy[n]['cs'][1] for n in ('256','4096','65536')]
def study_fitted():
    rows=[]
    for source,g,pairs in inputs(n=32768):
        if source not in ('chain','uniform20'):continue
        m=g.m
        for label,cfg,weight in policies():
            a,u,phi,L=cfg['a'],cfg['u'],cfg['phase']*math.pi/2,cfg['depth'] or m
            # First 32 random pairs. Worst-case complement uses the same inputs as pair_rank.py.
            typical=fidelity(g,pairs[:32],(a,u,phi,L))
            x=1001133 if m==20 else int(json.loads((here/'pair_rank.json').read_text())[12]['x'])
            assert 0<=x<1<<m
            xp=(1<<m)-1-x
            adversarial=component_metrics(x,xp,angles(m,g.bits,L,a,u),caps=(2,8,16,32),phi=phi)
            row=dict(source=source,policy=label,weight=weight,m=m,bits=g.bits,typical=typical,
                     x=x,xp=xp,complementary=adversarial)
            rows.append(row);display(row)
    return rows
def display(r):
    t=r['typical'];z=r['complementary']
    print('%10s %11s L %2d a %.3g u %.1f phi %.3f median-rank %.0f max-rank %.0f max-H16 %.3g | complementary rank %.0f ent %.4f row-count %d row-ent %.5f H2 %.5g H8 %.5g H16 %.5g H32 %.5g'%
         (r['source'],r['policy'],t['L'],t['a'],t['u'],t['phi'],t['median'][1],t['maximum'][1],t['maximum'][4],
          z['rank999'],z['entropy'],z['row_rank999'],z['row_entropy'],z['H']['2'],z['H']['8'],z['H']['16'],z['H']['32']),flush=True)
if __name__=='__main__':
    f=Path(__file__).with_suffix('.json')
    if '--read' in sys.argv:
        for row in json.loads(f.read_text()):display(row)
        sys.exit()
    rows=study_fitted()
    if '--save' in sys.argv:f.write_text(json.dumps(rows,indent=1))
    else:
        for r,s in zip(rows,json.loads(f.read_text()),strict=True):
            assert r['policy']==s['policy'] and r['weight']==s['weight']
            for cap in ['8','16','32']:assert abs(r['complementary']['H'][cap]-s['complementary']['H'][cap])<1e-6
            np.testing.assert_allclose(r['typical']['mean'],s['typical']['mean'],atol=1e-7,rtol=1e-6)
