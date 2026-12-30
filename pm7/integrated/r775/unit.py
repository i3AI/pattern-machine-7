import numpy as np
def norm(a):return a/np.maximum(np.linalg.norm(a,axis=-1,keepdims=True),1e-12)
class Narrow:
    def __init__(self,k,n):
        self.s=np.repeat(norm(np.random.default_rng([775,k,n,1]).normal(size=(1,n,8))),3,0)
        self.a=np.zeros_like(self.s);self.v=np.zeros_like(self.s)
        self.power=np.zeros((3,n));self.G=np.zeros((n,8,8));self.F=self.G.copy()
    def step(self,X,Y):
        B=np.linalg.solve(self.G+.5*np.eye(8),self.F);private=X@B
        weight=self.v/(self.power[:,:,None]+.5)
        s=self.s.copy();msg=np.einsum('nti,mni->mnt',X,s)
        received=np.roll(msg,1,axis=1)
        p=private+received[:,:,:,None]*weight[:,:,None,:]
        residual=Y-private
        self.power=.9*self.power+(received**2).sum(2)
        self.v=.9*self.v+np.einsum('mnt,nti->mni',received,residual)
        reply=np.einsum('nti,mni->mnt',residual,norm(self.v))
        reply[1]=np.roll(reply[1],32,axis=1);reply[2]=0
        feedback=np.roll(reply,-1,axis=1)
        self.a=.9*self.a+np.einsum('nti,mnt->mni',X,feedback)
        self.s[:2]=norm(self.a[:2])
        self.G=.9*self.G+X.transpose(0,2,1)@X
        self.F=.9*self.F+X.transpose(0,2,1)@Y
        return p,private,B,s,weight,feedback
