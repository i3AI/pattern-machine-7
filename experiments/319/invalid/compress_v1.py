"""Fixed-capacity predictors with admission by cross-site agreement."""
import numpy as np
from .consolidate_v1 import Consolidate

class Compress(Consolidate):
    def __init__(self,policy,limit=8):
        super().__init__('validate')
        self.policy=policy
        self.limit=limit
        # Last row is scratch space for an incoming candidate.
        k=limit+int(policy!='frozen')
        self.bank.capacity=k
        self.bank.gram=np.tile(.05*np.eye(3),(k,1,1))
        self.bank.cross=np.zeros((k,3,1))
        self.counts=np.zeros(k,int)

    def block(self,x,y):
        b=self.bank
        n=b.size
        if n:
            cost=((x.transpose(1,0,2)@b.maps()[:,:,0].T-y.T[:,:,None])**2).mean(1)
            self.counts[:n]+=len(x)*np.bincount(cost.argmin(1)[cost.min(1)<=.02],minlength=n)
        pick=super().block(x,y)
        if pick<0:return
        self.counts[n]=len(x)
        if b.size<=self.limit:return
        record=dict(site=pick)
        if self.policy=='merge':
            i,j=np.triu_indices(n,1)
            g=b.gram[:n]-.05*np.eye(3)
            gram=g[i]+b.gram[j];cross=b.cross[i]+b.cross[j]
            w=np.linalg.solve(gram,cross)
            old=b.maps()
            def delta(index):
                diff=w-old[index]
                return (diff.transpose(0,2,1)@g[index]@diff)[:,0,0]
            costs=delta(i)+delta(j)
            t=costs.argmin();keep=i[t];free=j[t]
            record.update(keep=keep,loss=costs[t],old=old[[keep,free],:,0],joint=w[t,:,0])
            b.gram[keep]=gram[t];b.cross[keep]=cross[t]
            self.counts[keep]+=self.counts[free]
        else:
            assert self.policy=='least'
            free=self.counts[:n].argmin()
        record.update(free=free)
        b.gram[free]=b.gram[n];b.cross[free]=b.cross[n]
        self.counts[free]=self.counts[n]
        b.size=n
        return record
