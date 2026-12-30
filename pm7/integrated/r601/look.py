import numpy as np
from pm7.integrated.r589.stack import unit,emit
from pm7.integrated.r594.teach import patches

def context(a):
    return np.stack([np.roll(a.reshape(-1,14,14),(-i,-j),(1,2)).reshape(-1,196) for i in range(-1,3) for j in range(-1,3) if i in (0,1) or j in (0,1)],-1)
class Memory:
    def __init__(self):
        self.mem={}
    def issue(self,key,x,R,width):
        if key not in self.mem:return np.zeros((*x.shape[:2],width))
        a,b=self.mem[key]
        return emit(x.reshape(-1,2,12),unit(a,b,R))[0].reshape(*x.shape[:2],width)
    def store(self,key,x,y):
        a=x.reshape(-1,2,12);b=y.reshape(len(a),-1)
        if key in self.mem:
            u,v=self.mem[key];a=np.concatenate((u,a));b=np.concatenate((v,b))
        self.mem[key]=(a[-4096:].copy(),b[-4096:].copy())
    def step(self,x,last,move,R,mask,observed,full=True):
        pred=(last+self.issue('fine',x,R[:2],4)/4).clip(0,1)
        self.store('fine',x[mask],4*(observed-last[mask]))
        err=100*np.mean((pred[mask]-observed)**2,-1)
        change=np.abs(pred-last).mean(-1)
        h=4*np.stack([context(change),context(move)],2)
        inputs=[h]
        if full:
            raw=h.copy();raw[:,:,0]=4*context(abs(last-.5).mean(-1))
            inputs.extend([4*np.stack([change,move],2)[...,None].repeat(12,-1),raw])
        scores=[]
        for i,u in enumerate(inputs):
            scores.append(self.issue(i,u,R[2:],1)[...,0])
            self.store(i,u[mask],err)
        return pred,scores
def infer(frames,y,last,move,R,order,k):
    x=4*patches(frames[:,:2]-.5).reshape(-1,2,196,12).transpose(0,2,1,3)
    shared=Memory();separate=[Memory(),Memory()]
    for t in range(0,len(y),8):
        a=slice(t,t+8);mask=(np.arange(8)[:,None],order[a,:8])
        args=x[a],last[a],move[a],R,mask,y[a][mask]
        p,(u,l,r)=shared.step(*args)
        b,(v,)=separate[(k+t//64)%2].step(*args,full=False)
        yield t,p,b,[u,l,r,np.roll(u.reshape(8,14,14),5,2).reshape(8,196),move[a],np.zeros_like(u),move[a],v,((p-y[a])**2).mean(2)]
