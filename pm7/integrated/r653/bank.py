import numpy as np
def pairs(x):
    y=x[4:62]
    return np.stack([np.column_stack([np.ones(58)]+[x[4+j:62+j] for j in l]) for l in [(-4,-3,-2,-1),(-2,-1,1,2)]]),y
def stats(x,y):
    t=x.swapaxes(1,2)
    return np.concatenate([t@x,t@y],2)
def fit(S):
    return np.linalg.solve(np.eye(17)+S[...,:17],S[...,17:])
class Bank:
    def __init__(self):
        self.S=np.zeros((6,2,17,21));self.age=np.full(6,-1);self.tmp=np.zeros((2,17,21))
    def pick(self,t,x,y,rule):
        if rule>=0:return rule,False
        if t==0:return 0,False
        s=np.concatenate([self.S,self.tmp[None]])[:,0]
        if rule==-1:loss=((x[0]@fit(s)-y)**2).mean((1,2))
        else:loss=((s[:,:,:17]/np.maximum(1,s[:,0,0,None,None])-x[0].T@x[0]/len(y))**2).sum((1,2))
        loss[:6][self.age<0]=np.inf
        i=loss.argmin()
        if i==6:
            i=self.age.argmin();self.S[i]=self.tmp
            return i,True
        return i,False
    def write(self,t,i,S):
        self.age[i]=t;self.S[i]+=S;self.tmp=S

