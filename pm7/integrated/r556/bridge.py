import numpy as np
from pm7.integrated.r546.unit import Unit
def fit(x,y):
    u=Unit(np.zeros((1,x.shape[1],y.shape[1])))
    p=np.zeros((1,1,y.shape[1]))
    for a,b in zip(x,y):u.observe(u.issue(a[None,None],p),b[None,None])
    return u.w[0]
def pair(y):
    return np.concatenate([np.roll(y,1,0),y],axis=1)
def small(y):
    return y.reshape(len(y),8,4).mean(-1)
def teach(b):
    x=pair(b);forecasts=[];weights=[]
    for h in (1,3):
        u=Unit(np.zeros((1,32,16)));queue={}
        pred=np.zeros_like(b)
        for t in range(1,len(x)):
            if t in queue:u.observe(queue.pop(t),b[t][None,None])
            queue[t+h]=u.issue(x[t][None,None],np.zeros((1,1,16)))
            pred[t]=queue[t+h][2][0,0]
        forecasts.append(pred);weights.append(u.w[0])
    return np.stack([small(np.hstack(forecasts)),small(x)]),np.hstack(weights)
def train(b,endpoints,visible):
    z,w=teach(b)
    T=[];R=[]
    for y,m in zip(endpoints,visible):
        ids=np.flatnonzero(m&np.r_[False,m[:-1]])
        X=small(pair(y))
        T.append([fit(X[ids],a[ids]) for a in z])
        readers=[]
        for h in (1,3):
            j=ids[ids%64<64-h]
            readers.append([fit(a[j],y[j+h]) for a in z])
        R.append(readers)
    return np.array(T),np.array(R),w
def compose(x,T,R):
    a=x@T
    return a,a@R,np.roll(a.reshape(2,len(x),2,4),2,3).reshape(a.shape)@R

