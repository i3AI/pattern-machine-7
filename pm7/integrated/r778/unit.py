import numpy as np
from pm7.integrated.r776.unit import Readout,norm
def update(previous,history):
    v=norm(history)
    v[1:]=np.where(np.linalg.norm(history[1:],axis=-1,keepdims=True)<1e-12,previous[1:],v[1:])
    return v
class Network:
    def __init__(self,k):
        self.s=np.zeros((5,4,4));self.s[:,:,0]=1.
        self.r=np.full((5,4),.5)
        self.a=self.s*0;self.c=self.r*0;self.head=Readout((5,),4)
        self.rng=np.random.default_rng([778,k,1])
    def block(self,b,x,y,truth):
        candidate=norm(self.rng.normal(size=(4,4)))
        s=self.s.copy();r=self.r.copy()
        if b%8==7:s[3]=candidate
        s[4]=truth
        z=np.einsum('nti,mni->mnt',x,s);a=np.einsum('mnt,mn->mt',z,r)
        p=a[:,:,None]*self.head.weights()[:,None]
        h=self.head.learn(a,y)
        self.c=.9*self.c+np.einsum('mnt,mt->mn',z,h)
        self.r=update(r,self.c)
        down=np.sign(self.c)[:,:,None]*h[:,None]
        self.a=.9*self.a+np.einsum('nti,mnt->mni',x,down)
        self.s=update(self.s,self.a)
        test=((x*x).sum((1,2))>0)&((z[2]**2).sum(1)<=1e-12)
        self.s[2,test]=candidate[test]
        return p,s,r,z,a,h,down
