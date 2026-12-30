from pm7.integrated.r626.local import targets,sides
import numpy as np
from pm7.integrated.r627.credit import add,Cell,Reader,low,inputs
class Read(Reader):
    def __init__(self,n):
        super().__init__(n)
        self.H=np.zeros((n+1,16));self.W=self.H.copy()
def utility(q,p,y,W):
    return (W**2).mean(1)-2*q*((p-y)@W.T)/16
class Parent(Cell):
    def train(self,q,p,y,W):
        if self.arm==2:return
        grad=self.x.T@((q-self.mean)*utility(q,p,y,W[:-1]))/len(q)
        self.t+=1;self.m=.9*self.m+.1*grad;self.v=.999*self.v+.001*grad**2
        self.W+=.01*(self.m/(1-.9**self.t))/(np.sqrt(self.v/(1-.999**self.t))+1e-8)
def stream(y,k):
    rng=np.random.default_rng([627,k]);test=np.random.default_rng([628,k])
    A,B,_=[rng.normal(size=(n+1,4))/np.sqrt(n) for n in (8,32,64)]
    child=Cell(A,0);decoder=Reader(4)
    cells=[Parent(B,j) for j in (0,2,0)]
    heads=[Read(n) for n in [4,4,4,32]]
    total=np.zeros(4)
    for t in range(3,len(y),4):
        if t>=7:
            label=low(y,t-4)
            child.learn(q,fast,label,decoder.W);decoder.fit(q,label)
        x=inputs(y,t)
        new=child.send(x.reshape(-1,8),rng.random((392,4)))
        u=rng.random((49,4))
        if t>=7:
            current=new.reshape(49,8,4)[:,:4]
            truth=targets(y,t-1,2,sides).reshape(7,2,7,2,4).transpose(0,2,1,3,4).reshape(49,4,4)
            mask=np.zeros((196,4),bool)
            for a in mask:a[test.permutation(4)[:2]]=True
            mask=mask.reshape(49,4,4)
            guess=np.stack([pred[0],pred[1],pred[3],q.reshape(49,8,4)[:,4:],np.broadcast_to(total/((t//4)*392),(49,4,4))])
            restored=np.where(mask,guess,current)
            allbits=np.concatenate([restored,current[None],guess[[0,3,4]],np.where(mask,guess[0],-current)[None]])
            forecasts=allbits@decoder.W[:-1]+decoder.W[-1]
            out=np.concatenate([forecasts[:6],pred[2:3],forecasts[6:]])
            yield t-4,out,truth,guess,current,mask,q,hidden,pred,decoder.W,fast,label
            for i,r in enumerate(heads):
                target=(truth if i==2 else current).reshape(49,16)
                if i<3:cells[i].train(hidden[i],pred[i].reshape(49,16),target,r.W)
                r.fit(hidden[i],target)
        q=new;total+=q.sum(0);fast=add(q)@decoder.W
        h=q.reshape(49,32)
        hidden=[c.send(h,u) for c in cells]+[h]
        pred=np.stack([(add(a)@r.W).reshape(49,4,4) for r,a in zip(heads,hidden)])
