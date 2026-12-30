import numpy as np
from pm7.integrated.r778.unit import norm
def hold(old,v):
    return np.where(np.linalg.norm(v,axis=-1,keepdims=True)<1e-12,old,norm(v))
class Network:
    def __init__(self,k):
        r=np.random.default_rng([779,k,1])
        self.s=np.repeat(norm(r.normal(size=(1,2,4))),6,0)
        self.r=np.repeat(norm(r.normal(size=(1,2))),6,0)
        self.a=self.s*0;self.c=self.r*0
        self.g=np.zeros((4,5,5));self.b=np.zeros((4,5,4))
        self.G=np.zeros((8,8));self.B=np.zeros((4,8,4))
        self.total=np.zeros((2,4));self.n=0.
        self.power=np.zeros((4,4));self.cross=np.zeros((4,4,4))
        self.pending=None
    def issue(self,x,y):
        X=x-self.total/max(1,self.n)
        Q=np.concatenate([y,np.ones((4,len(x),1))],2)
        base=Q@np.linalg.solve(self.g+.5*np.eye(5),self.b)
        z=np.einsum('tni,mni->mnt',X,self.s)
        a=np.einsum('mnt,mn->mt',z,self.r)
        u=X.reshape(len(x),8)
        m=np.stack([np.broadcast_to(a[0],(4,len(x))),a[2:],np.broadcast_to(a[1],(4,len(x))),np.broadcast_to(u.mean(1),(4,len(x)))])
        corr=m[:,:,:,None]*(self.cross/(self.power[:,:,None]+.5))[:,:,None,:]
        dense=u@np.linalg.solve(self.G+.5*np.eye(8),self.B)
        p=(base+np.concatenate([corr,np.zeros_like(base[None]),dense[None]])).clip(0,1)
        return p,(Q,base,X,z,m),a
    def learn(self,x,payload,Y):
        parts=[]
        for j,(a,d) in enumerate(zip(payload,[1,1,0,2,2])):
            data=a if self.pending is None else np.concatenate([self.pending[j],a],d)
            parts.append(np.take(data,range(data.shape[d]-4),d))
        self.pending=[np.take(a,range(60,64),d) for a,d in zip(payload,[1,1,0,2,2])]
        Q,b,X,z,m=parts
        E=Y-b
        self.power=.9*self.power+(m*m).sum(2)
        self.cross=.9*self.cross+np.einsum('mht,htd->mhd',m,E)
        feedback=np.einsum('mhd,htd->mht',self.cross/(self.power[:,:,None]+.5),E)
        h=np.vstack([feedback[0].sum(0),np.roll(feedback[2].sum(0),len(X)//2),feedback[1]])
        self.c=.9*self.c+np.einsum('mnt,mt->mn',z,h)
        self.r=hold(self.r,self.c)
        down=h[:,None]*np.sign(self.c)[:,:,None]
        self.a=.9*self.a+np.einsum('mnt,tni->mni',down,X)
        self.s=hold(self.s,self.a)
        self.g=.9*self.g+Q.transpose(0,2,1)@Q
        self.b=.9*self.b+Q.transpose(0,2,1)@Y
        U=X.reshape(len(X),8)
        self.G=.9*self.G+U.T@U;self.B=.9*self.B+U.T@E
        self.total=.9*self.total+x.sum(0);self.n=.9*self.n+len(x)
        return h,down
