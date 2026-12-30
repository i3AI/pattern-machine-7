import numpy as np

def vector(x):
    return np.concatenate([x.ravel(),[1.]])

def adjust(W,q,error):
    W+=error[:,None]*(.35*q/(1+q@q))

class Learner:
    def __init__(self,n=12):
        self.fast=np.zeros((n,2*n+1))
        self.slow=np.zeros_like(self.fast)
        self.flat=np.zeros((n,11*n+1))
        self.fill=np.zeros((n,12*n+1))
        self.side=np.zeros((4,n,n))
        self.raw=np.zeros((11,n))
        self.blocks=np.zeros((2,n))
        self.queue=np.zeros((4,n))
        self.cross=np.zeros((4,n))
        self.power=np.zeros((4,n))
    def block(self,x,mask):
        q=vector(self.blocks)
        slow=self.slow@q
        proposal=np.stack([slow,np.zeros_like(slow),self.queue[0],self.blocks[-1]])
        predictions=[];errors=[];trust=[];base=[]
        for obs,m in zip(x,mask):
            a=vector(self.raw[-2:])
            b=vector(self.raw)
            fast=np.clip(.5+self.fast@a,0,1)
            gain=np.clip(self.cross/(.1+self.power),0,1)
            prior=np.clip(fast+gain*proposal,0,1)
            e=np.where(m,obs-fast,0.)
            residual=np.where(m,obs-prior,0.)
            completion=np.clip(prior+np.einsum('kij,kj->ki',self.side,residual),0,1)
            z=np.where(m,obs-.5,0.)
            c=np.concatenate([z,b])
            simple=np.clip(.5+self.flat@b,0,1)
            filled=np.clip(.5+self.fill@c,0,1)
            ix=np.arange(len(m))
            left=np.maximum.accumulate(np.where(m,ix,-1))
            right=np.minimum.accumulate(np.where(m,ix,len(m))[::-1])[::-1]
            interp=(obs[np.where(left<0,right,left)]+obs[np.where(right==len(m),left,right)])/2
            predictions.append(np.where(m,np.vstack([prior,simple,fast]),np.vstack([completion,filled,interp])))
            base.append(fast);trust.append(gain);errors.append(e)
            adjust(self.fast,a,e)
            adjust(self.flat,b,np.where(m,obs-simple,0.))
            adjust(self.fill,c,np.where(m,obs-filled,0.))
            np.fill_diagonal(self.fill,0.)
            for W,f,d in zip(self.side,completion,residual):
                adjust(W,d,np.where(m,obs-f,0.))
                np.fill_diagonal(W,0.)
            self.power[:,m]=.98*self.power[:,m]+proposal[:,m]**2
            self.cross[:,m]=.98*self.cross[:,m]+proposal[:,m]*e[m]
            self.raw[:-1]=self.raw[1:];self.raw[-1]=z
        observed=np.sum(errors,0)/mask.sum(0)
        adjust(self.slow,q,observed-slow)
        self.blocks[0]=self.blocks[1];self.blocks[1]=observed
        self.queue[:-1]=self.queue[1:];self.queue[-1]=slow
        return np.stack(predictions),np.stack(trust),proposal,observed,np.stack(base)

def advance(agent,y,mask):
    observed=np.where(mask,y,0.)
    out=[agent.block(observed[i:i+4],mask[i:i+4]) for i in range(0,len(y),4)]
    P,G,S,O,F=map(np.stack,zip(*out))
    return dict(F=F.reshape(-1,12),P=P.reshape(-1,6,12),G=G.reshape(-1,4,12),S=S,O=O,**vars(agent))
