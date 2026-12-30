"""Prospective forecasts at three cutoffs. No simulated reading updates a clock."""
import numpy as np
from ..r434.network import Clock,Machine,inputs,Rule

class Reliability:
    def __init__(self):
        self.xx=np.ones((3,8));self.yy=self.xx.copy();self.xy=self.xx*0
    def combine(self,a,b):
        w=np.clip((self.xx-self.xy)/np.maximum(self.xx+self.yy-2*self.xy,1e-9),0,1)
        return a+w[:,None]*(b-a),w
    def update(self,a,b,truth):
        x=a-truth;y=np.broadcast_to(b-truth,x.shape)
        for state,val in ((self.xx,x*x),(self.yy,y*y),(self.xy,x*y)):
            state+=.05*(val.mean(1)-state)

class Lifetime(Machine):
    def __init__(self,initial):
        super().__init__(initial)
        self.endpoint=Clock()
        self.endpoint.previous=initial.copy()
        self.back=[np.zeros((8,8)) for _ in range(4)]
        self.trust=[Reliability() for _ in range(4)]
        self.direct=[Rule(9,8) for _ in range(3)]

    def trial(self,y,record=False):
        prev=self.fast.previous
        obs=inputs(prev,y).reshape(8,8,9)
        target=y[7::8]
        u=inputs(self.endpoint.previous,target)
        ahead=self.endpoint.issue(u)
        # The Fast clock issues all its conditional linear maps before observing the batch.
        c=self.fast
        c.issue(obs.reshape(-1,9))
        matrix=np.stack([rule.w for rule in c.reader.bank.models])
        combined=np.einsum('ma,mia->ia',c.alpha,matrix@c.maps[0])@c.inv
        traces=[];direct=[];last=[]
        for j,lead in enumerate((1,4,8)):
            a=obs[:,8-lead];v=a[:,1:]
            last.append(v)
            for _ in range(lead):v=combined[0]+v@combined[1:]
            traces.append(v);direct.append(a@self.direct[j].w)
        f=np.array(traces);direct=np.array(direct)
        signals=[ahead,self.back[0],-ahead,direct[-1]]
        mixes,weights=zip(*(g.combine(f,b) for g,b in zip(self.trust,signals)))
        out=np.stack([mixes[0],f,np.broadcast_to(ahead,f.shape),mixes[1],mixes[2],(f+ahead)/2,direct,mixes[3],np.array(last)])
        demo=None
        if record:
            demo=dict(x=np.array(last)[:,0],target=target[0],outputs=out[:,:,0],weights=weights,history=self.back[0][0],endpoint=u[0],rules=self.endpoint.candidates[:,0].copy(),alpha=self.endpoint.alpha,axes=self.endpoint.maps[0],fast=combined,flat=np.stack([r.w for r in self.direct]))
        for g,b in zip(self.trust,signals):g.update(f,b,target)
        for r,i in zip(self.direct,(7,4,0)):
            a=obs[:,i];r.add(a.T@a,a.T@target,len(a))
        self.back=self.back[1:]+[ahead]
        self.endpoint.observe(target)
        p,h,nll,_,_,_=super().block(y)
        assert np.allclose(p[1,7::8],f[0])
        original=np.r_[((p-y)**2).mean((1,2)),((h-y.reshape(8,8,8).mean(1))**2).mean((1,2)),nll.mean()]
        return out,target,weights[0],original,demo
