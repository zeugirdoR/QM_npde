"""Use this file as a template for tabular data and a scalar prediction set."""
import numpy as np
from droplet_inference import Droplet, PredictiveSet

rng = np.random.default_rng(2026)
x = rng.uniform(-1, 1, (2200, 2))
group = rng.choice([-1, 1], size=len(x))
y = group*(1+x[:, 0]**2) + .1*x[:, 1] + rng.normal(scale=.07, size=len(x))
data = np.column_stack([x,y])
labels = np.where(group[:,None]>0, 'upper', 'lower')
model = Droplet(data[:1200], labels[:1200], bandwidth=.2)
point = [.45, .1]
conditional = model.condition({0:point[0], 1:point[1]})
print('Free columns', conditional.free)
print('Mean and variance', conditional.mean[0], conditional.cov[0,0])
print('Probability of a positive response', 1-conditional.cdf(2,0))
print('Group probabilities', conditional.probabilities(0))
print('Fitted quantiles', [conditional.quantile(2,q) for q in (.05,.5,.95)])
print('Density gradient at the positive branch', model.gradient([*point,1.2]))
region = PredictiveSet(model, data[1200:1700], alpha=.1)
print('90% marginal prediction set at this input', region.ranges(point))
print('Held-out coverage', np.mean([region.contains(row[:-1],row[-1]) for row in data[1700:]]))
