"""Ratio against the best that ordinary sampling can do with this kind of model: leftover shape + K/(8N), best K from 2 to 24."""
import re
from core import *
x = grid(6); cur = None
for l in open('results/stage.txt'):
    if l.strip() in TRUTHS: cur = l.strip(); p = amp(TRUTHS[cur], x) ** 2; mu = p @ x; s = np.sqrt(p @ x ** 2 - mu ** 2); left = {K: H2(unit(basis(x, K, mu, s) @ (basis(x, K, mu, s).T @ np.sqrt(p))) ** 2, p) for K in range(2, 25)}
    m = re.search(r'uses +(\d+).*magnified +([\d.]+)\+-([\d.]+)', l)
    if m:
        N = int(m[1]); b, K = min((left[K] + K / (8 * N), K) for K in left)
        print('%-24s N=%6d ordinary at its theoretical best %.2e (degree %d)  magnified %.2e  ratio %.1f' % (cur, N, b, K, float(m[2]) * 1e-5, b / (float(m[2]) * 1e-5)))
