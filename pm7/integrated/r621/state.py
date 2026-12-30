import numpy as np
from copy import deepcopy
from pm7.integrated.r620.trust import weights,mappings
from pm7.integrated.r614.private import proposals
I=np.arange(8)
class Unit:
    groups=(('gram','cross'),('tables','log','keys','prev'),('T','risk','C','G','h'))
    def __init__(self,x):
        self.gram=np.tile(np.eye(8),(8,6,1,1));self.cross=np.zeros_like(self.gram)
        self.tables=[{} for _ in I];self.log=np.zeros((8,7));self.prev=x
        self.keys=np.array([np.full(8,6*(8**i-1)//7) for i in range(7)]).T
        self.T=np.zeros((8,8,8,8));self.risk=np.zeros((8,8))
        self.C=np.eye(64);self.G=np.zeros((8,2,2));self.h=np.zeros((8,2))
    def fork(self,donor,arm):
        obj=object.__new__(Unit)
        for bit,names in enumerate(self.groups):
            src=donor if arm&(1<<bit) else self
            for key in names:setattr(obj,key,deepcopy(getattr(src,key)))
        return obj
    def step(self,t,x,y,perm,mask):
        if t%128==0:self.W=mappings(self.C,np.zeros((8,8,2))+np.eye(8,2))[0][0]
        opts=np.zeros((8,8,8));opts[:,:6]=(x[:,None,None]@np.linalg.solve(self.gram,self.cross))[:,:,0]
        opts[:,6]=x;opts[:,7]=2*x-self.prev
        rows=[[self.tables[i].setdefault((d,k),np.zeros(8)) for d,k in enumerate(seq)] for i,seq in enumerate(self.keys)]
        counts=np.array(rows);p=(counts+.125)/(1+counts.sum(-1,keepdims=True))
        w=np.exp(self.log-self.log.max(1,keepdims=True));w/=w.sum(1,keepdims=True)
        B=np.einsum('id,ids->is',w,p)[I[:,None],perm];O=opts[I[:,None],perm]
        b=np.einsum('ij,ijd->id',B,O)
        v=mask[:4];j=mask[4:]
        edge=np.zeros((8,8),bool);edge[I[:,None],np.argsort(self.risk+np.eye(8)*1e15,kind='stable')[:,:3]]=True
        pick=((O[v]-y[v,None])**2).sum(2).argmin(1)
        c=np.einsum('js,ijsd->ijd',np.eye(8)[pick]-B[v],proposals(B,O,self.T[:,v]))
        a=edge[:,v,None];tr=b+(a*c).sum(1)/a.sum(1).clip(1)
        compact=np.einsum('id,idjh->jh',y[v]-b[v],self.W[v])/4
        d=np.stack([tr-b,compact],1);w=weights(self.G,self.h)
        pred=np.stack([b+np.einsum('ij,ijd->id',w,d),tr,b+compact,b,b+d.mean(1)])
        e=y-b
        self.G*=.99;self.h*=.99
        self.G[j]+=d[j]@d[j].transpose(0,2,1);self.h[j]+=np.einsum('ijk,ik->ij',d[j],e[j])
        self.C+=np.outer(e,e)
        win=((O-y[:,None])**2).sum(2).argmin(1)
        delta=np.einsum('js,ijsd->ijd',np.eye(8)[win]-B,proposals(B,O,self.T))
        self.risk=.95*self.risk+(((b-y)[:,None]+delta)**2).sum(-1)
        self.T=self.T*.98;self.T[I[:,None],I,win,win[:,None]]+=1
        winner=((opts-y[:,None])**2).sum(-1).argmin(1)
        m=winner<6;k=I[m];u=winner[m]
        self.gram[k,u]+=x[m,:,None]*x[m,None,:];self.cross[k,u]+=x[m,:,None]*y[m,None,:]
        self.log=.99*self.log+np.log(p[I,:,winner])
        for i in I:
            for r in rows[i]:r[winner[i]]+=1
        self.keys=(8*self.keys+winner[:,None])%(8**np.arange(7));self.prev=x
        return pred,O,B,w
