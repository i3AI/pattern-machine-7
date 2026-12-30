import numpy as np
from pm7.integrated.r622.contexts import Context,Unit,I,S
class Feedback(Context):
    def __init__(self,x,mode):
        super().__init__(x,0)
        self.policy=mode
    def learn(self,t,x,y,perm,mask,rng,quota=None):
        a=self.select(t,x)
        self.gram=self.grams[I[:,None],a,S]
        self.cross=self.crosses[I[:,None],a,S]
        out=Unit.step(self,t,x,y,perm,mask)
        pred=(x[:,None,None,None]@self.maps)[:,:,:,0]
        e=((pred-y[:,None,None])**2).sum(-1)
        self.cost=.95*self.cost+e.min(2,keepdims=True)
        after=self.cost.mean(2).argmin(1)
        loss=((out[1][:,6:]-y[:,None])**2).sum(-1).min(1)
        eligible=e.min((1,2))<loss
        bank,slot=np.divmod(e.reshape(8,12).argmin(1),6)
        allow=eligible.copy()
        if self.policy==0:allow&=bank==after
        elif self.policy==1:
            allow[:]=False
            allow[rng.choice(I[eligible],min(quota,eligible.sum()),replace=False)]=True
        j=I[allow];u=bank[j];v=slot[j]
        self.grams[j,u,v]+=x[j,:,None]*x[j,None,:]
        self.crosses[j,u,v]+=x[j,:,None]*y[j,None,:]
        self.maps[j,u,v]=np.linalg.solve(self.grams[j,u,v],self.crosses[j,u,v])
        return out,np.stack([a[:,0],eligible,allow,after!=a[:,0],bank,after,slot],1)
