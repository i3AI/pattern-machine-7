import numpy as np
from pm7.integrated.r646.laws import Memory
P=np.random.default_rng([651,99]).normal(0,.25,(16,4))
def step(m,x):
    m.add(x,np.zeros(32,int),m.history)
    F=m.predictors(m.fits[:,0],np.zeros(32,int))[0]
    return F,(x[:,None]@F)[:,:,0],(x[:,None]@m.fits[:,0])[:,:,0]

class Loop:
    def __init__(self):
        self.low,self.high,self.raw=Memory(),Memory(),Memory()
        self.delay=[];self.pending={};self.hist=[]
        self.inv=np.broadcast_to(np.eye(17),(2,24,8,17,17)).copy()
        self.W=np.zeros((2,24,8,17,4))
    def observe(self,t,x):
        x=np.pad(x,((0,8),(0,0)))
        for i,u in self.pending.pop(t,[]):
            v=self.inv[i]@u[...,None]
            gain=v/(1+u[...,None,:]@v)
            self.inv[i]-=gain@v.swapaxes(-1,-2)
            self.W[i]+=gain@(x[:24,None,None]-u[...,None,:]@self.W[i])
        self.hist=(self.hist+[x])[-4:]
        F,z,pool=step(self.low,x)
        if t%3!=2:return
        msg=np.tanh(F[0].reshape(32,16)@P)
        up=step(self.high,msg)[1][0];raw=step(self.raw,x)[1][0]
        stale=self.delay[0] if len(self.delay)==32 else np.zeros_like(up)
        self.delay=(self.delay+[up])[-32:]
        flat=np.column_stack([np.zeros_like(x)]*(4-len(self.hist))+self.hist)
        U=np.zeros((2,24,8,17));U[:,:,:,0]=1
        U[:,:,:7,1:5]=x[:24,None];U[:,:,:6,5:9]=z[:,:24,None]
        U[:,:,6,5:9]=pool[:,:24]
        U[:,:,:5,9:13]=np.stack([up,raw,stale,msg,np.tanh(flat@P)],1)[:24]
        U[:,:,7,1:]=flat[:24]
        for i,h in enumerate([1,8]):self.pending.setdefault(t+h,[]).append((i,U[i]))
        return U,(U[...,None,:]@self.W)[...,0,:],F[0,:24],self.low.selected[:24].copy()

