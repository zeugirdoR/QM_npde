"""Known scaling check: total uses needed to reach a target error, ordinary D/(8 H2) against refit-and-magnify, noise-free, D directions."""
import numpy as np
# each stage: n runs at magnification m = phi/theta, theta^2 = D/(4 I); I += n (sin(phi)/sin(phi/m))^2; cost n m
def uses(D, H, phi=.4, runs=25, first=300):
    I = first; N = first
    while D / (8 * I) > H:
        th = np.sqrt(D / (4 * I)); m = max(1, int(phi / th) | 1); n = runs * D
        g = (np.sin(m * th) / np.sin(th)) ** 2 if m > 1 else 1; need = (D / (8 * H) - I) / g
        n = min(n, int(np.ceil(need))); I += n * g; N += n * m + 24 * m
    return N
print('uses of the source to reach a squared Hellinger error H2, ideal')
for D in (6, 16, 63):
    print('directions', D, [(h, 'ordinary %d' % (D / (8 * h)), 'magnified %d' % uses(D, h), 'ratio %.1f' % (D / (8 * h) / uses(D, h))) for h in (1e-3, 1e-4, 1e-5, 1e-6, 1e-7)])
