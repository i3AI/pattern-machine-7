import numpy as np
from pm7.integrated.r648.higher import Higher
from pm7.integrated.r641.correct import sufficient,posterior

class Ask:
    def __init__(self,k):
        self.h=Higher(k);self.queue=[]
    def propose(self,u,a,x,order,F):
        h=self.h
        if len(u.hist)<2 or any(i!=a for i,v in u.hist[-2:]):
            h.hist=[];self.queue=[]
            return None
        last,now=[v.reshape(32,4) for _,v in u.hist[-2:]]
        rec=h.encode(F[0],last,now)
        msg=h.forecast(rec)[[0,4,5]]
        old=self.queue[0] if len(self.queue)==32 else None
        self.queue=(self.queue+[msg])[-32:];h.add(rec)
        if old is None:return None
        L,i,ok=u.ties[a].routing()
        A=np.concatenate([F[:1],old])
        p=(now[:,None]@A)[:,:,0]
        gap=abs(((p[1:]-p[0])[:,i]*x).sum(2))*ok
        rank=np.stack([gap[0],np.zeros(len(x)),(x*x).sum(1),gap[1],gap[2]])
        eligible=order[64:]
        J=eligible[np.argsort(-rank[:,eligible],axis=1,kind='stable')[:,:8]]
        return J,(L,A,p,F[1],rank)
    def decide(self,x,J,seen,cache):
        L,A,p,long,rank=cache
        mask=L[:,J].transpose(1,0,2).astype(float)
        S=mask@sufficient(x[J].reshape(-1,4),seen.ravel()).reshape(5,8,-1)
        err=(((p[:2]@x[J].transpose(0,2,1)[:,None]-seen[:,None,None])**2)*mask[:,None]).sum(3)
        choose=np.stack([err[:,1]<err[:,0],np.zeros((5,32),bool)],1).reshape(10,32)
        mu=np.where(choose[...,None],p[1],p[0])
        B=np.where(choose[...,None,None],A[1],A[0])
        S=np.repeat(S,2,axis=0)
        fresh=posterior(S.reshape(320,-1),np.zeros((320,4)),.25)[0]
        z=(.9*posterior(S.reshape(320,-1),mu.reshape(320,4),.0025)[0]+.1*fresh).reshape(10,32,4)
        return np.stack([z,(z[:,:,None]@B)[:,:,0],(z[:,:,None]@long)[:,:,0]]).reshape(3,10,128),choose

