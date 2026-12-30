import numpy as np
from pm7.integrated.r776.unit import Sender,Readout,norm
class Native:
    def __init__(self,k):
        r=np.random.default_rng([777,k,1])
        self.leaf=Sender(np.repeat(norm(r.normal(size=(1,3,4))),5,0))
        self.relay=Sender(np.repeat(norm(r.normal(size=(1,3))),4,0))
        self.start=self.relay.w[0].copy()
        self.head=Readout((5,),4);self.short=Readout((3,),4)
        self.G=np.zeros((12,12));self.F=np.zeros((12,4))
        self.g=np.zeros((5,5));self.c=np.zeros((5,4))
        self.total=np.zeros((3,4));self.count=0;self.pending=None
    def step(self,x,y):
        X=x-self.total/max(1,self.count)
        Q=np.column_stack([y,np.ones(len(y))])
        base=Q@np.linalg.solve(self.g+.5*np.eye(5),self.c)
        z=np.einsum('tni,mni->tmn',X,self.leaf.w)
        flat=X.reshape(len(x),12)
        a=np.column_stack([np.einsum('tmn,mn->tm',z[:,:4],self.relay.w),flat.mean(1)])
        corr=np.concatenate([a[:,:,None]*self.head.weights(),(z[:,4]@self.short.weights())[:,None],np.zeros((len(x),1,4)),(flat@np.linalg.solve(self.G+.5*np.eye(12),self.F))[:,None]],1)
        pred=(base[:,None]+corr).clip(0,1)
        current=(X,Q,base,z,a)
        done=[u[:-1] if self.pending is None else np.concatenate([p,u[:-1]]) for u,p in zip(current,self.pending or [None]*5)]
        Y=y[1:] if self.pending is None else y
        self.pending=[u[-1:] for u in current]
        prev,q,b,h,m=done;err=Y-b
        reply=self.head.learn(m.T,err)
        direct=self.short.learn(h[:,4].T,err)
        self.relay.learn(h[:,:4].transpose(1,0,2),reply[:4])
        down=reply[:4,None]*np.sign(self.relay.a)[:,:,None];down[[1,3]]=0
        feedback=np.concatenate([down,direct[None]])
        old=self.leaf.w.copy()
        self.leaf.learn(prev.transpose(1,0,2),feedback)
        self.leaf.w[[1,3]]=old[[1,3]]
        self.relay.w[[2,3]]=self.start
        f=prev.reshape(len(prev),12)
        self.G=.9*self.G+f.T@f;self.F=.9*self.F+f.T@err
        self.g=.9*self.g+q.T@q;self.c=.9*self.c+q.T@Y
        self.total=.9*self.total+x.sum(0);self.count=.9*self.count+len(x)
        return pred,X,base,z,a,reply.T,feedback.transpose(2,0,1)

