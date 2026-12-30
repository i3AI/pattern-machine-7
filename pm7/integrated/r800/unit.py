from pm7.integrated.r799.unit import *

class Planner:
    def __init__(self,u,mode,ideal=None):
        self.u=u;self.mode=mode;self.ideal=ideal
        self.z=u.frame.z if ideal is None else ideal[0]
        self.scale=2*np.sqrt(u.frame.radius2) if ideal is None else 1.
    def step(self,y,key):
        if self.ideal is not None:return self.ideal[1](y,key)
        lookup=self.u.gate[key] | (self.mode=='Direct')
        a=np.concatenate([y,np.ones(y.shape[:-1]+(1,))],-1)
        out=(a@self.u.frame.T[key])[...,:2]
        if lookup.any():
            d=((y[lookup][:,:,None]-self.z)**2).sum(-1)
            g=self.u.m[key[lookup,None],d.argmin(2)]
            ok=(d.min(2)<=self.u.frame.radius2)&(g>=0)
            out[lookup]=np.where(ok[:,:,None],self.z[g],np.nan)
        return out
    def solve(self,allowed,final,target,draw):
        if self.mode=='Shift':target=(target+5)%64
        def loss(y):
            err=np.linalg.norm(y-self.z[target][:,None],axis=-1)/(7*self.scale)
            return np.nan_to_num(err,nan=1.).clip(0,1).mean(2)
        N=len(target);ix=np.arange(N)[:,None]
        y=self.z[final][:,None].astype(float)
        if self.mode=='Sample':
            path=np.take_along_axis(allowed.transpose(0,2,1),draw,1)
            y=np.repeat(y,19,1)
            for j in range(7,-1,-1):y=self.step(y,path[:,:,j])
        else:
            path=np.empty((N,1,0),int)
            for j in range(7,-1,-1):
                key=np.tile(allowed[:,j],(1,y.shape[1]))
                y=self.step(np.repeat(y,3,1),key)
                path=np.concatenate([key[:,:,None],np.repeat(path,3,1)],2)
                keep=loss(y).argsort(1,kind='stable')[:,:1 if 'Greedy' in self.mode else 8]
                y=y[ix,keep];path=path[ix,keep]
        pred=loss(y);i=pred.argmin(1);g=np.arange(N)
        return path[g,i],pred[g,i]
