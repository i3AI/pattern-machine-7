import numpy as np

def revise(maps,weights,x,y):
    loss=((x@maps-y)**2).sum((1,2))
    score=np.log(.9*weights+.1/len(weights))-loss/.6
    p=np.exp(score-score.max())
    return p/p.sum()

def infer(maps,g,stale,x,y):
    def fit(center,penalty=24):
        return np.linalg.solve(x.T@x+penalty*np.eye(8),x.T@y+penalty*center)
    def blend(w):
        return np.einsum('i,ijk->jk',w,maps)
    p=revise(maps,g,x,y)
    q=revise(maps,np.ones_like(g)/len(g),x,y)
    return np.stack([fit(0,2),blend(g),fit(blend(g)),fit(stale),fit(blend(p)),blend(p),fit(blend(q)),np.zeros((8,8))]),p,q
