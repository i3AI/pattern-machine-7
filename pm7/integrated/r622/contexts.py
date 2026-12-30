import numpy as np
from pm7.integrated.r621.state import Unit,I
S=np.arange(6)
class Context(Unit):
    def __init__(self,x,mode):
        super().__init__(x)
        self.mode=mode
        self.grams=np.repeat(self.gram[:,None],2,1)
        self.crosses=np.zeros_like(self.grams)
        self.cost=np.zeros((8,2,6))
        self.smooth=x.copy();self.centers=np.zeros((8,2,8));self.count=np.zeros((8,2))
        self.maps=np.zeros_like(self.grams)
    def select(self,t,x):
        if self.mode==0:
            return np.repeat(self.cost.mean(2).argmin(1)[:,None],6,axis=1)
        if self.mode==1:return self.cost.argmin(1)
        self.smooth=.95*self.smooth+.05*x
        a=np.full(8,t) if t<2 else ((self.centers-self.smooth[:,None])**2).sum(2).argmin(1)
        self.count[I,a]+=1
        self.centers[I,a]+=(self.smooth-self.centers[I,a])/self.count[I,a,None]
        return np.repeat(a[:,None],6,axis=1)
    def issue(self,t,x,y,perm,mask):
        a=self.select(t,x)
        self.gram=self.grams[I[:,None],a,S]
        self.cross=self.crosses[I[:,None],a,S]
        out=super().step(t,x,y,perm,mask)
        if self.mode==2:
            self.grams[I[:,None],a,S]=self.gram
            self.crosses[I[:,None],a,S]=self.cross
        else:
            pred=(x[:,None,None,None]@self.maps)[:,:,:,0]
            e=((pred-y[:,None,None])**2).sum(-1)
            self.cost=.95*self.cost+(e.min(2,keepdims=True) if self.mode==0 else e)
            loss=((out[1][:,6:]-y[:,None])**2).sum(-1).min(1)
            j=I[e.min((1,2))<loss]
            u,v=np.divmod(e[j].reshape(len(j),12).argmin(1),6)
            self.grams[j,u,v]+=x[j,:,None]*x[j,None,:]
            self.crosses[j,u,v]+=x[j,:,None]*y[j,None,:]
            self.maps[j,u,v]=np.linalg.solve(self.grams[j,u,v],self.crosses[j,u,v])
        return out,a
