import numpy as np
from itertools import combinations
from ..r444.memory import Bank

def combine(a,b):
    xx,xy,n=[u+v for u,v in zip(a,b)]
    return (xx,xy,n),np.linalg.solve(xx+.001*n*np.eye(len(xy)),xy)

def minimal(stats,weights):
    best=None
    for i,j in combinations(range(len(stats)),2):
        fit,w=combine(stats[i],stats[j])
        cost=sum((w-weights[k])@stats[k][0]@(w-weights[k]) for k in (i,j))
        if best is None or cost<best[0]:best=(cost,i,j,fit,w)
    return best

class Continual(Bank):
    def __init__(self,pool):
        super().__init__()
        self.pool=pool;self.stats=[];self.events=[];self.step=0
    def learn(self,h,x,y,target,maps):
        self.step+=1
        self.loss=((x@maps-y)**2).mean((1,2))
        def error(w):
            return ((x@(h@w).reshape(8,8)-y)**2).mean()
        for w,loss,_ in self.pending:
            loss.append(float(self.loss[1:].min()-error(w)) if self.saved else 1.)
        accepted=False
        if self.pending and len(self.pending[0][1])==2:
            w,margin,stat=self.pending.popleft()
            if min(margin)>=.01:
                if len(self.saved)==6:
                    cost,i,j=0,-1,0
                    if self.pool:
                        cost,i,j,fit,merged=minimal(self.stats,self.saved)
                        self.stats[i]=fit;self.saved[i]=merged
                        self.loss[i+1]=error(merged)
                        del self.stats[j]
                    del self.saved[j]
                    self.loss=np.delete(self.loss,j+1)
                    self.events.append([self.step,i,j,cost])
                self.saved.append(w)
                if self.pool:self.stats.append(stat)
                self.loss=np.r_[self.loss,error(w)]
                self.pending.clear();self.age=0;accepted=True
        xx=h.T@h;xy=h.T@target.ravel()
        self.globalfit.update(xx,xy);self.recent.update(xx,xy)
        if not accepted:self.age+=1
        if self.age>=8:
            m=self.recent
            self.pending.append((m.w.copy(),[],(m.xx.copy(),m.xy.copy(),m.n) if self.pool else None))
        return accepted
