"""Example balanced groups in the main 12-bit study, verified by source and gate counts."""
from grp_study import *
from group_gate.build import circuit
def check(save):
    examples=json.loads(Path('grp_check.json').read_text())['events'][::4]
    assert len(examples)==9
    md=['# Fitted group circuits','','Each circuit uses four coordinates and three bits per coordinate. Inputs are packed integer labels for a single illustrative group. Sample sizes determine the calibration. All nine programs use merged coherent rotations. The complete study tests these inputs against the independent row-query calculation. Source and resource checks are separate from the full gate-level replay of the 117 small fixtures.','','| File | Angle a | Exponent u | Phase | Active weight | Qubits | Two-qubit gates |','|---|---:|---:|---:|---:|---:|---:|']
    for r in examples:
        g,n=r['g'],r['n'];s,l=fitted(n,'coh'+str(g))
        code=circuit(r['inputs'],3,12,s.a,s.u,s.phi(),merge=True)
        p=Path('group_gate')/('fitted_g%d_n%d.qasm'%(g,n))
        assert code.count('cx ')+code.count('cz ')==r['twoqubit'] and code.count('measure ')==12*g
        if save:p.write_text(code)
        else:assert p.read_text()==code
        md.append('| %s | %.2f | %.1f | %s | %.6f | %d | %d |'%(p.name,s.a,s.u,'π' if s.mode=='pi' else 'π/2',l,12*g,r['twoqubit']))
    md.extend(['','For a fitted density, permute the observations independently once per pass and partition into groups. Replace the basis-state preparation by the actual packed inputs of each group. Pool every measured row from all groups with equal weight. Multiply normalized pooled counts by the stated active weight and add the original empirical frequencies times one minus that weight. The study used 65,536 total row labels per fit.',''])
    note=Path('group_gate/FITTED.md')
    if save:note.write_text('\n'.join(md))
    else:assert note.read_text()=='\n'.join(md)
    print('\n'.join(md))
if __name__=='__main__':check('--save' in sys.argv)
