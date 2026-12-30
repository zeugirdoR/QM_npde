from circ import *
from qiskit_aer import AerSimulator
from qiskit_aer.noise import NoiseModel
import qiskit_ibm_runtime.fake_provider as fp
import concurrent.futures as cf, time
d = target()[1:]; th = np.arcsin(np.linalg.norm(d)); print('angle %.3f' % th, 'misfit', d.round(3))
rng = np.random.default_rng(3)
from qiskit.circuit import Parameter
z = Parameter('z')
def compiled(be, m, flat, seeds=6):
    c = circuit(m, tpl=z, flat=flat)
    ts = [transpile(c, be, optimization_level=3, seed_transpiler=s) for s in range(seeds)]
    def cost(t):                                                   # expected error of gates and readout
        e = 0.
        for g in t.data:
            q = tuple(t.find_bit(b).index for b in g.qubits)
            if g.operation.name in ('cz', 'measure', 'sx', 'x', 'rzz'): e += be.target[g.operation.name][q].error or 0
        return e
    return min(ts, key=cost)
def probs(sim, t, v, shots=300000):
    n = sim.run(t.assign_parameters({z: v}), shots=shots, seed_simulator=int(1 + v)).result().get_counts(); p = np.zeros(2 ** Q)
    for k, c in n.items(): p[int(k, 2)] = c / shots
    return p
def est(p, p0, F, m):
    """Ratio to the null run removes the bias; F is the fraction of clean runs."""
    q = p / p0; q = 1 + (q / q.mean() - 1) / F; return read(np.maximum(q, 1e-3) / 2 ** Q, m)
name, ms = sys.argv[1], [int(x) for x in sys.argv[2].split(',')]
be = getattr(fp, name)(); sim = AerSimulator.from_backend(be)
for m in ms:
    t0 = time.time(); t = compiled(be, m, True); u = compiled(be, m, False)
    p, p0, F = probs(sim, t, 1.), probs(sim, t, 0.), probs(sim, u, 0.)[0]
    ideal = np.real(Statevector(circuit(m, False)).data) ** 2; out = []
    for N in (3000, 30000, 300000):
        n = N // m
        def err(P, P0, f): return np.mean([np.sum((est(rng.multinomial(n, P) / n, P0, f, m) - d) ** 2) for _ in range(400)])
        out.append('N=%d: %.1e / %.1e' % (N, err(ideal, np.ones(2 ** Q) / 2 ** Q, 1.), err(p, p0, F)))
    print(name, 'm=%d two-qubit gates %d, clean runs %.2f | squared error, ideal / noisy: ' % (m, t.count_ops().get('cz', 0), F) + '   '.join(out), '| bias %.1e | %.0f s' % (np.sum((est(p, p0, F, m) - d) ** 2), time.time() - t0), flush=True)
