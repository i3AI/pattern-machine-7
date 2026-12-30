from copy import deepcopy
import numpy as np
from ..r434.readout_v1 import Reader
from ..r434.context_v1 import Rule

def pool(models):
    xx,xy,w,n=[np.stack([getattr(m,k) for m in models]) for k in ('xx','xy','w','n')]
    i,j=np.triu_indices(len(models),1)
    total=n[i]+n[j]
    a=xx[i]+xx[j]
    b=xy[i]+xy[j]
    pooled=np.linalg.solve(a+.001*total[:,None,None]*np.eye(9),b)
    def cost(k):
        d=pooled-w[k]
        return (d*(xx[k]@d)).sum((1,2))
    costs=cost(i)+cost(j)
    t=costs.argmin()
    m=Rule(9,8)
    m.add(a[t],b[t],total[t])
    return i[t],j[t],m,costs[t]

class Bounded(Reader):
    def __init__(self,reader,combine):
        self.__dict__.update(reader.__dict__)
        self.combine=combine
        self.bank.capacity=29
        self.events=[]
        self.step=0

    def learn(self,x,y):
        self.step+=1
        super().learn(x,y)
        b=self.bank
        if len(b.models)<29:return
        i,j,cost=-1,0,0
        mass=sum(m.n for m in b.models)
        if self.combine:
            i,j,m,cost=pool(b.models[:-1])
            b.models[i]=m
            self.errors[i]=x@m.w-y
            b.loss[i]=(self.errors[i]**2).mean()/((y*y).mean()+1e-9)
        del b.models[j]
        self.errors=np.delete(self.errors,j,axis=0)
        b.loss=np.delete(b.loss,j)
        self.events.append([self.step,i,j,cost,mass,sum(m.n for m in b.models)])

def fork(net,combine):
    out=deepcopy(net)
    out.fast.reader=Bounded(out.fast.reader,combine)
    return out
