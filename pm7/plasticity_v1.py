"""Keep causal selection separate from delayed learning assignments."""
import numpy as np
from .router_v1 import Router
from .compose_v1 import Compose

def assignments(x,check=False):
    now=[];later=[];ready=[]
    for z in x:
        router=Router(True)
        labels=[];complete=len(z)+1
        for t in range(0,len(z),64):
            labels.extend(router.choose(np.stack([z[t:t+64]]*2),t)[0])
            if len(router.models)==2:complete=min(complete,t+64)
        now.append(np.array(labels));ready.append(complete)
        revised=now[-1].copy()
        if complete<len(z):
            # Models are frozen after fitting. Use only at updates after completion.
            costs=[]
            for f,p,d in router.models:
                err=z[1:]-z[:-1]@f[0]
                costs.append(2*((err@p[0])*err).sum(1)+d)
            cost=np.stack(costs)
            idx=np.arange(48,len(z)-16)
            due=((idx+16)//64+1)*64
            idx=idx[(due>=complete)&(due<len(z))]
            c=np.lib.stride_tricks.sliding_window_view(cost,16,axis=1)[:,idx-8]
            cum=np.pad(c.cumsum(2),((0,0),(0,0),(1,0)))
            scores=cum+cum[::-1,:,-1:]-cum[::-1]
            start,split=np.divmod(scores.transpose(1,0,2).reshape(len(idx),34).argmin(1),17)
            revised[idx]=np.where(split>7,start,1-start)
            if check:
                for i in idx[::431]:
                    pairs=[(sum(cost[s if j<k else 1-s,i-8+j] for j in range(16)),s if 7<k else 1-s) for s in (0,1) for k in range(17)]
                    assert min(pairs,key=lambda p:p[0])[1]==revised[i]
                    t=((i+16)//64+1)*64
                    assert i+8<t and complete<=t
        later.append(revised)
    return 2*now[0]+now[1],2*later[0]+later[1],ready

class Queue(Compose):
    def __init__(self,Q):
        super().__init__(Q,'shared')
        self.pending=[np.empty((0,64)) for _ in range(4)]
        self.count=np.zeros(4,int)
    def update(self,x,pair,target,y):
        rows=np.column_stack((x.transpose(1,0,2).reshape(-1,16),
                              target.transpose(1,0,2).reshape(-1,16),y))
        for j in np.unique(pair):
            a=np.concatenate((self.pending[j],rows[pair==j]))
            if len(a)>=64:
                u=a[:64]
                super().update(u[:,:16].reshape(64,2,8).transpose(1,0,2),np.full(64,j),
                               u[:,16:32].reshape(64,2,8).transpose(1,0,2),u[:,32:])
                self.count[j]+=1
                a=a[64:]
            self.pending[j]=a.copy()
