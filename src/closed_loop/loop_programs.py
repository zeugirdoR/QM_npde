"""Compile and fully replay fitted examples from held-out groups."""
from loop_study import *
from loop_gate import build,verify
def generate(save):
    md=['# Fitted circuits','','Each example is the first scheduled group from the first test dataset for the specified family and sample size. An observation uses 12 bits. The compact program computes a switch mask. Decode it with build.decode, using the original rows below. The physical_rows program also implements a reversible decoder in hardware. Its gate counts include all the conditional swaps. The compact circuits receive independent amplitude checks. The expanded examples have source and count checks, with a separate full-state verification on the eight small data-register fixtures.','','| File stem | Packed rows | Bits per coordinate | Rounds | Weight | Switch qubits | Two-qubit gates | Expanded qubits | Expanded two-qubit gates |','|---|---|---:|---:|---:|---:|---:|---:|---:|']
    results=[]
    for n in ds.SIZES:
        for family in ('chain','joint','blocks'):
            r=next(r for r in records(False) if r['case']==family and r['n']==n)
            grid,X,ids,p,w=prep(r)
            for g in (2,4):
                key='coh'+str(g)
                s,l=fitted(n,key)
                vals,weight,code=next(programs(X,grid.bits,key,B,r['seed']))
                assert weight==l and vals==data(ids,r)[:g].tolist()
                expanded=next(programs(X,grid.bits,key,B,r['seed'],True))[2]
                stem='fit_%s_g%d_n%d'%(family,g,n)
                v=run(grid,s,[vals],probs=True)
                ps=verify.physical(code)
                err=float(abs(np.abs(ps)**2-v).max())
                assert err<1e-11
                costs=[]
                for f,src in [(stem,code),(stem+'_physical',expanded)]:
                    p=Path('loop_gate')/(f+'.qasm')
                    if save:p.write_text(src)
                    else:assert p.read_text()==src
                    costs.append((src.count('measure '),src.count('cx ')+src.count('cz ')))
                assert costs[0][0]==g//2*grid.d and costs[1][0]==g//2*grid.d+12*g
                results.append(dict(inputs=vals,stem=stem,err=err,costs=costs,rule=asdict(s),weight=l))
                md.append('| %s | %s | %d | %d | %.6f | %d | %d | %d | %d |'%(stem,vals,grid.bits,s.L,l,*costs[0],*costs[1]))
    md.append('')
    note=Path('loop_gate/FITTED.md')
    if save:
        note.write_text('\n'.join(md));Path('loop_programs.json').write_text(json.dumps(results,indent=1))
    else:assert note.read_text()=='\n'.join(md)
    print('Fitted schedules',len(results),'worst error',max(z['err'] for z in results))
if __name__=='__main__':generate('--save' in sys.argv)
