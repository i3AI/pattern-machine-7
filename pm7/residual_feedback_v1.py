"""Local forecasts and corrections from other units, shared across streams."""
import numpy as np
from .downward_v2 import Map,join

class Feedback:
    def __init__(self,width):
        d=4*(width+1)
        self.local=Map(16,4)
        self.correction=Map(d,4)
        self.upper=Map(d,4)
        self.joint=Map(d+16,4)
        self.no_context=Map(20,4)
        self.tail=np.zeros((4,4))
    def step(self,x,y,h,old,learn):
        history=np.vstack([self.tail,y])
        l=np.lib.stride_tricks.sliding_window_view(history[:-1],4,axis=0).reshape(len(x),16)
        self.tail=history[-4:].copy()
        u=join(x,h)
        j=np.column_stack([l,u])
        n=np.column_stack([l,x])
        p=l@self.local.w
        out=np.stack([p+u@self.correction.w,p,u@self.upper.w,j@self.joint.w,
                      p+join(x,old)@self.correction.w,n@self.no_context.w,y],1)
        if learn:
            self.correction.update(u,y-p)
            for m,a in [(self.local,l),(self.upper,u),(self.joint,j),(self.no_context,n)]:
                m.update(a,y)
        return out,l

class Readout:
    def __init__(self,d,k):
        self.decoders=[Map(2*d,k) for _ in range(4)]
        self.device=Map(4,1)
    def step(self,msgs,C,Y,cmd,target,learn,practice):
        # batch, receiver, probe, sensor
        out=[]
        for j,m in enumerate(self.decoders):
            x=C[:,j]
            d=x.shape[-1]
            out.append((x@m.w[:d])[:,None]+msgs[:,:,j,None,None]*(x@m.w[d:])[:,None])
            if learn:
                m.update(join(x.reshape(-1,d),np.repeat(msgs[:,-1,j,None],x.shape[1],axis=0)),
                         Y[:,j].reshape(-1,Y.shape[-1]))
        pred=cmd[:,None]*(msgs@self.device.w[:,0])
        if practice:self.device.update(cmd[:,None]*msgs[:,-1],target[:,None])
        return np.stack(out,2),pred
