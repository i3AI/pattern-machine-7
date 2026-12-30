import numpy as np
class Parts:
    def __init__(self,second):
        self.second=second
        self.proj=second.proj
        self.queue={}
        self.errors=np.zeros((2,8,8))
    def observe(self,t,x,i,s,y):
        err=self.queue.pop(t)-y
        self.errors+=err[:,:,None]*err[:,None,:]
        self.second.observe(x,i,s,y)
    def issue(self,t,x):
        self.queue[t+8]=x@np.stack(self.second.maps[:2])
    def finish(self):
        d=self.errors[0]-self.errors[1]
        v,U=np.linalg.eigh(d)
        self.rank=int(sum(v<0))
        self.P=U[:,v<0]@U[:,v<0].T
        a,b=self.second.maps[:2]
        self.maps=[b+(a-b)@self.P,a if np.trace(d)<0 else b,(a+b)/2,a+(b-a)@self.P,a,b]
    def predict(self,j,x,true):
        return np.c_[x@self.proj[0],x@self.maps[j]] if j<6 else true

