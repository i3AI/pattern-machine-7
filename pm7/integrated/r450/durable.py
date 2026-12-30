from collections import deque
import numpy as np
from ..r449.learning import Learner,correct
from ..r445.consolidate import minimal

class Durable(Learner):
    def __init__(self,bank,hat,a,b):
        super().__init__(np.stack(bank.saved),hat,a,b,'Belief')
        self.stats=list(bank.stats)
        self.age=0;self.waiting=deque()
    def step(self,x,y):
        m,p,maps=self.predict(x[:16],y[:16])
        without,_=correct(maps[:-1],x[:16],y[:16])
        h=self.pending[0]
        X=x[16:32];Y=y[16:32]
        best=((X@maps[:-1]-Y)**2).mean((1,2)).min()
        for w,stat,margin in self.waiting:
            err=((X@(h@w).reshape(8,8)-Y)**2).mean()
            margin.append(best-err)
        event=None
        if self.waiting and len(self.waiting[0][2])==2:
            w,stat,margin=self.waiting.popleft()
            if min(margin)>=.01:
                cost,i,j,fit,merged=minimal(self.stats,self.w)
                self.stats[i]=fit;del self.stats[j];self.stats.append(stat)
                self.w[i]=merged;self.w=np.vstack([np.delete(self.w,j,axis=0),w])
                self.waiting.clear();self.age=0
                event=[i,j,cost,*margin]
        self.learn(X,Y)
        if event is None:self.age+=1
        if self.age>=16:
            f=self.fit
            self.waiting.append((f.w.copy(),(f.xx.copy(),f.xy.copy(),f.n),[]))
        return m,without,p,maps,event
