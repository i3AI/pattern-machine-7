import numpy as np
from pm7.integrated.r654.switch import start,fit,stats

rng=np.random.default_rng([656,99])
Q=np.column_stack([np.ones(4),rng.choice([-.5,.5],(4,16))])
tags=rng.choice([-.5,.5],(6,4))

class View:
    def __init__(self):
        self.b=start();self.m=self.b['banks'][0];self.n=0
        self.total=np.zeros(4);self.count=0
    def read(self,X):
        w=fit(self.m.S[self.m.i])
        return X[1]@w[1],(Q@w[0]).mean(0),self.m.i
    def learn(self,X,y):
        S=stats(X,y);c=self.b['candidate']
        p=X[0]@fit(np.concatenate([self.m.S[:,0],c[None,0]]))
        self.m.finish(self.n,X,y,p,c,self.n>=8,S)
        self.b['buffer'][self.n%8]=S;self.n+=1
        if self.n%8==0:self.b['candidate']=self.b['buffer'].sum(0)
        self.total+=y.sum(0);self.count+=len(y)

def features(x,y,msg,slot,late):
    base=np.column_stack([np.ones(8),y])
    def cross(v):
        g=np.column_stack([np.ones(8),np.broadcast_to(v,(8,4))])
        return (g[:,:,None]*base[:,None,:]).reshape(8,25)
    return np.stack([cross(msg),np.pad(np.column_stack([base,x[:,1:]]),((0,0),(0,4))),
                     cross(np.zeros(4)),cross(x[:,1:].reshape(8,4,4).mean(1)),cross(tags[slot]),late])

class Link:
    def __init__(self):
        self.S=np.zeros((6,25,29));self.loss=np.full((7,4),.25)
    def predict(self,f,base,paired):
        W=np.linalg.solve(self.S[:,:,:25]+np.eye(25),self.S[:,:,25:])
        plain=np.concatenate([f@W,base[None]])
        var=np.maximum(self.loss,.001)
        w=var[-1]/(var[-1]+var)
        pred=base+w[:,None]*(plain-base) if paired else plain
        return pred,plain,w
    def add(self,f,plain,y):
        self.S+=stats(f,y)
        self.loss+=(((plain-y)**2).mean(1)-self.loss)/32

