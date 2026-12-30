import numpy as np
from collections import deque
from ..r443.combine import features

def design(a,b):
    linear=np.einsum('ik,jl->ijkl',b,np.eye(8)).reshape(64,64)
    return np.column_stack([linear,features(a[None],b[None])[0]])

class Fit:
    def __init__(self,length=None):
        self.xx=np.zeros((192,192));self.xy=np.zeros(192)
        self.n=0;self.w=np.zeros(192)
        self.queue=deque(maxlen=length) if length else None
    def update(self,xx,xy):
        if self.queue is not None:
            if len(self.queue)==self.queue.maxlen:
                u,v=self.queue.popleft()
                self.xx-=u;self.xy-=v;self.n-=64
            self.queue.append((xx,xy))
        self.xx+=xx;self.xy+=xy;self.n+=64
        self.w=np.linalg.solve(self.xx+.001*self.n*np.eye(192),self.xy)

class Bank:
    def __init__(self):
        self.globalfit=Fit();self.recent=Fit(8)
        self.saved=[];self.loss=np.zeros(1)
        self.pending=deque();self.age=0

    def predict(self,h):
        w=np.stack([self.recent.w,*self.saved])
        g=np.exp(-12*(self.loss-self.loss.min()));g/=g.sum()
        maps=(w@h.T).reshape(-1,8,8)
        return np.stack([(h@self.globalfit.w).reshape(8,8),maps[0],(g@maps.reshape(len(g),64)).reshape(8,8)]),maps,g

    def learn(self,h,x,y,target,maps):
        self.loss=((x@maps-y)**2).mean((1,2))
        accepted=False
        if len(self.saved)<6:
            for w,loss in self.pending:
                err=((x@(h@w).reshape(8,8)-y)**2).mean()
                loss.append(float(self.loss[1:].min()-err) if self.saved else 1.)
            if self.pending and len(self.pending[0][1])==2:
                w,margin=self.pending.popleft()
                if min(margin)>=.01:
                    self.saved.append(w)
                    self.loss=np.r_[self.loss,((x@(h@w).reshape(8,8)-y)**2).mean()]
                    self.pending.clear();self.age=0;accepted=True
        xx=h.T@h;xy=h.T@target.ravel()
        self.globalfit.update(xx,xy);self.recent.update(xx,xy)
        if not accepted:self.age+=1
        if self.age>=8 and len(self.saved)<6:self.pending.append((self.recent.w.copy(),[]))
        return accepted
