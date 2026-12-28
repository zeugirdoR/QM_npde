"""Shared pilot fits, scores and classical translations."""
import numpy as np
import model as m
EPS=m.EPS

def norm2(x):
    y=x*x
    return y/y.sum()

def pilots(g,X):
    """Same full-data estimator as before, plus four leave-one-block-out root estimates."""
    p,q,h=m.pilot(g,X)
    folds=np.array_split(X,4)
    a=np.stack([np.sqrt(m.pilot(g,np.concatenate(folds[:i]+folds[i+1:]))[1]) for i in range(4)])
    return np.sqrt(q),a.mean(0),np.sqrt(p),np.sqrt(h)

def direction(s,b):
    return (1.-EPS)*s*b/np.sqrt((1.-EPS)*s*s+EPS/s.size)

def score(q,b):return 1.-b@np.sqrt((1-EPS)*q+EPS/b.size)

def translations(g,a):
    y=a.reshape((g.B,)*g.d)
    return np.stack([a]+[np.roll(y,t,axis=g.d-1-j).ravel() for j in range(g.d) for t in (-1,1)])
