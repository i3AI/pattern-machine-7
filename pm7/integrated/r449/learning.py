import numpy as np
from ..r448.geometry import project
from ..r444.memory import design,Fit
from ..r446.inference import revise

def correct(maps,x,y):
    p=revise(maps,np.ones(len(maps))/len(maps),x,y)
    c=np.einsum('i,ijk->jk',p,maps)
    return np.linalg.solve(x.T@x+24*np.eye(8),x.T@y+24*c),p

def sensor_design(x,h):
    return np.einsum('ni,ijk->njk',x,h.reshape(8,8,-1)).reshape(-1,h.shape[1])

class Learner:
    def __init__(self,w,hat,a,b,mode,operator=None):
        self.w=w;self.hat=hat;self.a=a;self.b=b;self.mode=mode
        self.fit=Fit(16) if mode in ('Belief','Evidence') else None
        self.operator=operator

    def predict(self,x,y):
        h=design(self.a,self.b)
        maps=(self.w@h.T).reshape(-1,8,8)
        if self.mode!='Frozen':
            if self.fit is not None:extra=(h@self.fit.w).reshape(8,8)
            elif self.mode=='Privileged':extra=self.b@self.operator
            else:extra=np.zeros((8,8))
            maps=np.concatenate([maps,extra[None]])
        m,p=correct(maps,x,y)
        self.pending=(h,maps,x,y)
        self.a,self.b=self.b,project(m,self.hat)
        return m,p,maps

    def learn(self,x,y):
        h,maps,u,v=self.pending
        if self.mode=='Belief':
            m,_=correct(maps,np.vstack([u,x]),np.vstack([v,y]))
            target=project(m,self.hat).ravel()
        elif self.mode=='Evidence':
            h=sensor_design(x,h);target=y.ravel()
        else:return
        # Fit counts 64 equations by default. Scale to that convention.
        scale=64/len(h)
        self.fit.update(scale*(h.T@h),scale*(h.T@target))
