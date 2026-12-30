import numpy as np
from pm7.integrated.r641.correct import sufficient,posterior
from pm7.integrated.r648.higher import Higher

class Return:
    def __init__(self,k):
        self.high=Higher(k);self.queue=[]
        self.xy=np.zeros((5,32));self.xx=self.xy.copy()
    def issue(self,u,a,x,I,y,F):
        h=self.high
        if len(u.hist)<2 or any(i!=a for i,v in u.hist[-2:]):
            h.hist=[];self.queue=[]
            return None
        last,now=[v.reshape(32,4) for _,v in u.hist[-2:]]
        rec=h.encode(F[0],last,now)
        msg=h.forecast(rec)[[0,4,3,5,0]]
        old=self.queue[0] if len(self.queue)==32 else np.broadcast_to(F[0],msg.shape)
        self.queue=(self.queue+[msg])[-32:];h.add(rec)
        if len(h.hist)<=32:return None
        alpha=np.clip(self.xy/(1+self.xx),0,1)
        w=np.stack([alpha[0],np.zeros(32),np.full(32,.5),*alpha[1:],np.ones(32)])
        chosen=old[[0,0,0,1,2,3,4,0]]
        A=F[0]+w[:,:,None,None]*(chosen-F[0])
        prior=(now[:,None]@A)[:,:,0]
        L,idx,ok=u.ties[a].routing()
        S=L[:,I].astype(float)@sufficient(x[I],y)
        fresh=posterior(S,np.zeros((32,4)),.25)[0]
        current=.9*posterior(S,prior,.0025)[0]+.1*fresh
        states=np.stack([current,(current[:,:,None,:]@A)[:,:,0],(current[:,:,None,:]@F[1])[:,:,0]])
        diff=(now[:,None]@(old-F[0]))[:,:,0]
        return states.reshape(3,8,128),w,(L,diff,prior[1],current[6]),prior
    def update(self,x,y,cache):
        L,diff,base,selftarget=cache
        S=L.astype(float)@sufficient(x,y)
        G=S[:,:16].reshape(32,4,4)
        v=(diff[:,:,None,:]@G)[:,:,0]
        xy=(diff*S[None,:,16:20]-v*base).sum(2)
        xy[4]=(v[4]*(selftarget-base)).sum(1)
        self.xy=self.xy*(191/192)+xy
        self.xx=self.xx*(191/192)+(v*diff).sum(2)
