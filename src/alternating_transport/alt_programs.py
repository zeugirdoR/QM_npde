"""Twelve-bit executable examples from the first chain test dataset of each size."""
from alt_study import *
from alt_gate.build import circuit
def check(save):
    md=['# Fitted alternating exchanges','','The inputs are the first group after shuffling the first held-out chain dataset of each sample size. Each row has four coordinates and three bits per coordinate. The eight-row circuits reuse the four-row selection. Every program uses phase π and merges the two consecutive equal rotations at each reversal. Counts are for this compilation before routing. The full gate replay in verify.py covers the 129 small fixtures. These nine larger examples have source and resource checks only.','','| File | Packed inputs | a | u | c | Active weight | Qubits | Two-qubit gates |','|---|---|---:|---:|---:|---:|---:|---:|']
    for n in ds.SIZES:
        r=next(r for r in records(False) if r['case']=='chain' and r['n']==n)
        grid,X,ids,p,w=prep(r)
        for g in (2,4,8):
            key='coh'+str(g) if g<8 else 'transfer8'
            s,l=fitted(n,key)
            vals,weight,code=next(programs(X,3,key,B,r['seed']))
            assert weight==l and s.mode=='pi' and vals==data(ids,r,False)[:g].tolist()
            assert code==circuit(vals,3,12,s.a,s.u,s.c,s.phi(),merge=True)
            p=Path('alt_gate')/('fitted_g%d_n%d.qasm'%(g,n))
            expected=4*((3*12-1)*(2*g-3)+g*11)+11*g
            assert code.count('cx ')+code.count('cz ')==expected and code.count('measure ')==12*g
            if save:p.write_text(code)
            else:assert p.read_text()==code
            md.append('| %s | %s | %.2f | %.1f | %.2f | %.6f | %d | %d |'%(p.name,vals,s.a,s.u,s.c,l,12*g,expected))
    md.extend(['','For each independently shuffled pass, partition the observations into disjoint groups, replace the basis preparations with the actual labels, and pool all measured rows from every group. Multiply normalized pooled counts by the listed weight and add the empirical frequencies times one minus that weight. The budget is 65,536 recorded row labels per fit.',''])
    note=Path('alt_gate/FITTED.md')
    if save:note.write_text('\n'.join(md))
    else:assert note.read_text()=='\n'.join(md)
    print('\n'.join(md))
if __name__=='__main__':check('--save' in sys.argv)
