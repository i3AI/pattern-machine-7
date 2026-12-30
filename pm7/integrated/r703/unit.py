import numpy as np
def gram(a):
    i,j=np.triu_indices(a.shape[1])
    return (a@a.transpose(0,2,1))[:,i,j]
def features(x,p):
    # x contains blocks of 128 symbols, p contains the 112 causal forecasts per block.
    j=np.arange(105)[:,None]+np.arange(8)
    raw=np.eye(16)[x[:,j].reshape(-1,8)]
    f=p[:,j].reshape(-1,8,2,16)
    yield gram(f.reshape(-1,16,16))
    yield gram(raw)
    yield gram(f[:,:,0])
    yield gram(f[:,:,1])
    yield gram(f[:,-1])
    yield gram(f.mean(1))
    yield f.reshape(-1,256)
    yield raw.reshape(-1,128)
def fit(x,p,y):
    mu=y.mean()
    layers=[]
    for a in features(x,p):
        m=a.mean(0)
        a=a-m
        w=np.linalg.solve(a.T@a+np.eye(a.shape[1]),a.T@(y-mu))
        layers.append((m,w))
    return mu,layers
def predict(model,x,p):
    mu,layers=model
    ans=[np.clip(mu+(a-m)@w,0,1) for a,(m,w) in zip(features(x,p),layers)]
    now=p[:,7:].reshape(-1,2,16)
    return np.stack(ans+[np.full(len(now),mu),(now[:,0]*now[:,1]).sum(1)],1)
def truth(x):
    j=np.arange(7,112)
    return (x[:,j+1,None]==x[:,j[:,None]+np.arange(9,17)]).mean(-1).ravel()
